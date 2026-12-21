"""Phase 1: build the track list.

Spotify is used for metadata only (titles, artists, genres). It provides no
audio, and its Developer Terms forbid training ML models on Spotify content,
so nothing from here is ever fed to a model as training data.

Usage:
    # Pull your Liked Songs (needs SPOTIPY_* values in .env, see .env.example)
    python -m vibe_search.ingest spotify

    # Or skip Spotify and normalise a CSV you wrote yourself (title,artist columns)
    python -m vibe_search.ingest csv my_tracks.csv

    # Then pick a reproducible subset for the MVP
    python -m vibe_search.ingest subset --n 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

from vibe_search.library import (
    DEFAULT_LIBRARY,
    DEFAULT_SUBSET,
    Track,
    read_library,
    sample_subset,
    write_library,
)

SCOPE = "user-library-read"


def spotify_client():
    """Create an authenticated Spotify client.

    The first run opens a browser to approve access; spotipy then caches the
    token in `.cache` (git-ignored) so later runs are silent.
    """
    import spotipy
    from dotenv import load_dotenv
    from spotipy.oauth2 import SpotifyOAuth

    load_dotenv()
    # SpotifyOAuth reads SPOTIPY_CLIENT_ID / _SECRET / _REDIRECT_URI from the env.
    return spotipy.Spotify(auth_manager=SpotifyOAuth(scope=SCOPE), retries=5)


def track_from_spotify(item: dict) -> Track:
    """Convert one item of GET /me/tracks into a Track."""
    t = item["track"]
    return Track(
        track_id=t["id"],
        title=t["name"],
        # Keep only the primary artist: preview search works best with one name.
        artist=t["artists"][0]["name"] if t.get("artists") else "",
        album=(t.get("album") or {}).get("name", ""),
        duration_ms=t.get("duration_ms"),
        spotify_url=(t.get("external_urls") or {}).get("spotify", ""),
    )


def fetch_saved_tracks(sp, limit: int | None = None) -> tuple[list[Track], dict[str, str]]:
    """Page through Liked Songs. Returns tracks and a track_id -> artist_id map."""
    tracks: list[Track] = []
    artist_ids: dict[str, str] = {}
    page = sp.current_user_saved_tracks(limit=50)
    while page:
        for item in page["items"]:
            t = item.get("track")
            # Local files and unavailable tracks come back with no id; skip them.
            if not t or not t.get("id"):
                continue
            tracks.append(track_from_spotify(item))
            if t.get("artists"):
                artist_ids[t["id"]] = t["artists"][0]["id"]
            if limit and len(tracks) >= limit:
                return tracks, artist_ids
        print(f"  fetched {len(tracks)} tracks...")
        page = sp.next(page) if page.get("next") else None
    return tracks, artist_ids


def add_genres(sp, tracks: list[Track], artist_ids: dict[str, str]) -> None:
    """Fill in artist genres (used later for the tag-only baseline).

    Spotify removed the batch /artists endpoint in Feb 2026, so this is one
    request per unique artist. It is optional for that reason.
    """
    cache: dict[str, str] = {}
    for t in tracks:
        aid = artist_ids.get(t.track_id)
        if not aid:
            continue
        if aid not in cache:
            artist = sp.artist(aid)
            cache[aid] = "|".join(artist.get("genres") or [])
        t.genres = cache[aid]
    print(f"  looked up genres for {len(cache)} artists")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.ingest", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_sp = sub.add_parser("spotify", help="fetch Liked Songs from Spotify")
    p_sp.add_argument("--out", type=Path, default=DEFAULT_LIBRARY)
    p_sp.add_argument("--limit", type=int, help="stop after this many tracks")
    p_sp.add_argument("--no-genres", action="store_true",
                      help="skip the per-artist genre lookups (faster)")

    p_csv = sub.add_parser("csv", help="use a hand-written CSV with title,artist columns")
    p_csv.add_argument("path", type=Path)
    p_csv.add_argument("--out", type=Path, default=DEFAULT_LIBRARY)

    p_sub = sub.add_parser("subset", help="pick a reproducible random subset")
    p_sub.add_argument("--n", type=int, default=200)
    p_sub.add_argument("--seed", type=int, default=0)
    p_sub.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    p_sub.add_argument("--out", type=Path, default=DEFAULT_SUBSET)

    args = parser.parse_args(argv)

    if args.cmd == "spotify":
        sp = spotify_client()
        tracks, artist_ids = fetch_saved_tracks(sp, limit=args.limit)
        if not args.no_genres:
            add_genres(sp, tracks, artist_ids)
        write_library(tracks, args.out)
        print(f"Wrote {len(tracks)} tracks to {args.out}")
    elif args.cmd == "csv":
        tracks = read_library(args.path)
        write_library(tracks, args.out)
        print(f"Wrote {len(tracks)} tracks to {args.out}")
    elif args.cmd == "subset":
        tracks = read_library(args.library)
        subset = sample_subset(tracks, args.n, seed=args.seed)
        write_library(subset, args.out)
        print(f"Wrote {len(subset)} of {len(tracks)} tracks to {args.out}")


if __name__ == "__main__":
    main()
