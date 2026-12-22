"""The track list that every later phase works from.

A library is a CSV with one row per track. It can come from Spotify (see
`ingest.py`) or from a CSV you write by hand. Only `title` and `artist` are
required; everything else is optional and left blank when unknown.
"""

from __future__ import annotations

import csv
import hashlib
import os
import random
from contextlib import contextmanager
from dataclasses import asdict, dataclass, fields
from pathlib import Path

DEFAULT_LIBRARY = Path("data/library.csv")
DEFAULT_SUBSET = Path("data/subset.csv")


@contextmanager
def atomic_open(path: Path, mode: str = "w", **kwargs):
    """Write to a temporary file, then swap it into place.

    Long runs save their progress often. If one is interrupted in the middle of
    a save, the previous version survives instead of a half-written file.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with open(tmp, mode, **kwargs) as f:
        yield f
    os.replace(tmp, path)


@dataclass
class Track:
    track_id: str
    title: str
    artist: str
    album: str = ""
    duration_ms: int | None = None
    genres: str = ""  # artist genres from Spotify, joined with "|"
    spotify_url: str = ""


COLUMNS = [f.name for f in fields(Track)]


def make_track_id(title: str, artist: str) -> str:
    """Stable id for tracks that don't come from Spotify (hand-written CSVs)."""
    key = f"{artist.strip().lower()}::{title.strip().lower()}"
    return "local-" + hashlib.sha1(key.encode()).hexdigest()[:12]


def read_library(path: Path) -> list[Track]:
    """Read a library CSV. Accepts hand-written files with only title,artist."""
    tracks = []
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        missing = {"title", "artist"} - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing required columns: {sorted(missing)}")
        for row in reader:
            title = (row.get("title") or "").strip()
            artist = (row.get("artist") or "").strip()
            if not title or not artist:
                continue  # skip blank lines in hand-written files
            duration = (row.get("duration_ms") or "").strip()
            tracks.append(
                Track(
                    track_id=(row.get("track_id") or "").strip() or make_track_id(title, artist),
                    title=title,
                    artist=artist,
                    album=(row.get("album") or "").strip(),
                    duration_ms=int(float(duration)) if duration else None,
                    genres=(row.get("genres") or "").strip(),
                    spotify_url=(row.get("spotify_url") or "").strip(),
                )
            )
    return tracks


def write_library(tracks: list[Track], path: Path) -> None:
    with atomic_open(path, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        for t in tracks:
            row = asdict(t)
            row["duration_ms"] = "" if t.duration_ms is None else t.duration_ms
            writer.writerow(row)


def sample_subset(tracks: list[Track], n: int, seed: int = 0) -> list[Track]:
    """Pick n tracks at random, reproducibly.

    A fixed seed matters: later phases (embeddings, evaluation) should all see
    the same subset, so results are comparable between runs and models.
    """
    if n >= len(tracks):
        return list(tracks)
    rng = random.Random(seed)
    return rng.sample(tracks, n)
