"""Turn ranked search hits into a playlist, and save playlists to disk.

Search answers "which clips are closest to this text?". A good playlist needs a
little more: no repeated songs, and not ten tracks in a row by one artist. That
logic lives here, away from the UI, so it can be tested without a model.
"""

from __future__ import annotations

import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from vibe_search.audio import normalize
from vibe_search.library import Track
from vibe_search.search import Hit

PLAYLIST_DIR = Path("data/playlists")
PLAYLIST_COLUMNS = ["position", "title", "artist", "album", "score", "mood",
                    "spotify_url", "track_id"]


@dataclass
class PlaylistItem:
    track: Track
    score: float  # cosine similarity to the mood text; useful for ranking only
    mood: str = ""


def _key(text: str) -> str:
    # normalize() keeps only a-z and 0-9, so a title like "東京" becomes empty.
    # Fall back to the raw text, or all such titles would look the same.
    return normalize(text) or text.strip().lower()


def build_playlist(hits: list[Hit], tracks: dict[str, Track], length: int,
                   max_per_artist: int | None = None, mood: str = "") -> list[PlaylistItem]:
    """Walk the hits from best to worst, keeping those that fit the rules.

    `hits` should cover the whole library, not just the top `length`, so there
    are spare tracks to use when some are skipped. The result can still be
    shorter than `length` if the rules rule out too much of a small library.
    """
    items: list[PlaylistItem] = []
    seen_songs: set[tuple[str, str]] = set()
    per_artist: dict[str, int] = {}
    for hit in hits:
        if len(items) >= length:
            break
        track = tracks.get(hit.track_id)
        if track is None:
            continue  # embedded once, but no longer in the track list
        artist = _key(track.artist)
        # The same song is often saved twice (single and album version).
        song = (artist, _key(track.title))
        if song in seen_songs:
            continue
        if max_per_artist and per_artist.get(artist, 0) >= max_per_artist:
            continue
        seen_songs.add(song)
        per_artist[artist] = per_artist.get(artist, 0) + 1
        items.append(PlaylistItem(track, hit.score, mood))
    return items


def save_playlist(items: list[PlaylistItem], name: str, folder: Path = PLAYLIST_DIR) -> Path:
    """Write a playlist CSV and return its path. Never overwrites an older one."""
    folder.mkdir(parents=True, exist_ok=True)
    # Keep letters, digits, spaces and dashes only, so a name can't be a path.
    stem = " ".join(re.sub(r"[^\w\- ]+", " ", name).split())[:60].strip()
    stem = stem or f"playlist {datetime.now():%Y-%m-%d %H%M}"
    path, n = folder / f"{stem}.csv", 2
    while path.exists():
        path, n = folder / f"{stem} ({n}).csv", n + 1
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=PLAYLIST_COLUMNS)
        writer.writeheader()
        for i, item in enumerate(items, 1):
            t = item.track
            writer.writerow({"position": i, "title": t.title, "artist": t.artist,
                             "album": t.album, "score": f"{item.score:.4f}",
                             "mood": item.mood, "spotify_url": t.spotify_url,
                             "track_id": t.track_id})
    return path


def load_playlist(path: Path) -> list[PlaylistItem]:
    with open(path, newline="", encoding="utf-8") as f:
        return [PlaylistItem(Track(r["track_id"], r["title"], r["artist"], r["album"],
                                   spotify_url=r["spotify_url"]),
                             float(r["score"]), r["mood"])
                for r in csv.DictReader(f)]


def list_playlists(folder: Path = PLAYLIST_DIR) -> list[str]:
    """Names of saved playlists, newest first."""
    files = sorted(folder.glob("*.csv"), key=lambda p: p.stat().st_mtime, reverse=True)
    return [p.stem for p in files]
