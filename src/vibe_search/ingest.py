"""Phase 1: build the track list.

Spotify is used for metadata only (titles, artists, genres). It provides no
audio, and its Developer Terms forbid training ML models on Spotify content,
so nothing from here is ever fed to a model as training data.

Usage:
    # Pull your Liked Songs (needs SPOTIPY_* values in .env, see .env.example)
    python -m vibe_search.ingest spotify

    # Or skip Spotify and normalise a CSV you wrote yourself (title,artist columns)
    python -m vibe_search.ingest csv my_tracks.csv

    # Then pick a reproducible subset, used for evaluation
    python -m vibe_search.ingest subset --n 200
"""

from __future__ import annotations

import argparse
import time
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
PAGE_DELAY_S = 0.3    # between 50-track pages of Liked Songs
MAX_WAIT_S = 120       # longer Retry-After than this => stop instead of sleeping
MAX_SHORT_WAITS = 10   # consecutive short 429s tolerated per call
ARTIST_DELAY_S = 0.15  # between per-artist genre lookups (one request each)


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
    # 429 is deliberately NOT in status_forcelist: urllib3 would otherwise sleep
    # for whatever Retry-After says, uncapped (we have seen ~24 hours). Instead
    # 429s surface as SpotifyException and `call_with_backoff` decides.
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(scope=SCOPE),
        retries=5,
        status_retries=5,
        backoff_factor=1.0,
        status_forcelist=(500, 502, 503, 504),
    )


class RateLimited(Exception):
    """Spotify asked us to wait longer than we are willing to."""

    def __init__(self, retry_after_s: int):
        self.retry_after_s = retry_after_s
        super().__init__(f"rate limited for {retry_after_s}s")


def call_with_backoff(fn, *args, **kwargs):
    """Call a spotipy method; sleep through short 429s, give up on long ones."""
    from spotipy.exceptions import SpotifyException

    for _ in range(MAX_SHORT_WAITS):
        try:
            return fn(*args, **kwargs)
        except SpotifyException as e:
            if e.http_status != 429:
                raise
            wait = int((e.headers or {}).get("Retry-After", 5))
            if wait > MAX_WAIT_S:
                raise RateLimited(wait) from e
            print(f"  rate limited; waiting {wait}s...")
            time.sleep(wait + 1)
    raise RateLimited(MAX_WAIT_S)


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


def fetch_saved_tracks(sp, limit: int | None = None) -> tuple[list[Track], dict[str, str], bool]:
    """Page through Liked Songs, newest first.

    Returns tracks, a track_id -> artist_id map, and whether we reached the end
    of the list (False if `limit` or a rate limit cut it short).
    """
    tracks: list[Track] = []
    artist_ids: dict[str, str] = {}
    page = call_with_backoff(sp.current_user_saved_tracks, limit=50)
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
                return tracks, artist_ids, False
        print(f"  fetched {len(tracks)} tracks...")
        # Pace ourselves so we stay under the rolling rate limit instead of
        # bouncing off it (each bounce costs a multi-second wait anyway).
        time.sleep(PAGE_DELAY_S)
        try:
            page = call_with_backoff(sp.next, page) if page.get("next") else None
        except RateLimited as e:
            # Keep what we have rather than losing it; re-run after the cooldown.
            print(f"  STOPPED EARLY: Spotify rate limit, retry in ~{e.retry_after_s / 3600:.1f}h. "
                  f"Keeping the {len(tracks)} tracks fetched so far.")
            return tracks, artist_ids, False
    return tracks, artist_ids, True


def merge_previous(tracks: list[Track], previous: list[Track], complete: bool) -> list[Track]:
    """Combine a new import with the library file from last time.

    Genres cost one request per artist, so known ones are carried over. After a
    partial import we also keep the old tracks it didn't reach; after a complete
    one, a track that is missing was un-liked, so it goes.
    """
    old = {t.track_id: t for t in previous}
    for t in tracks:
        if t.track_id in old:
            t.genres = t.genres or old[t.track_id].genres
    if complete:
        return tracks
    fetched = {t.track_id for t in tracks}
    return tracks + [t for t in previous if t.track_id not in fetched]


def add_genres(sp, tracks: list[Track], artist_ids: dict[str, str]) -> None:
    """Fill in artist genres (used later for the tag-only baseline).

    Spotify removed the batch /artists endpoint in Feb 2026, so this is one
    request per unique artist. It is optional for that reason.
    """
    cache: dict[str, str] = {}
    for t in tracks:
        aid = artist_ids.get(t.track_id)
        if not aid or t.genres:
            continue
        if aid not in cache:
            try:
                artist = call_with_backoff(sp.artist, aid)
            except RateLimited as e:
                print(f"  STOPPED genre lookups: rate limited ~{e.retry_after_s / 3600:.1f}h; "
                      "remaining tracks get no genres.")
                break
            time.sleep(ARTIST_DELAY_S)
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
    p_sub.add_argument("--force", action="store_true", help="replace an existing subset")

    args = parser.parse_args(argv)

    if args.cmd == "spotify":
        sp = spotify_client()
        tracks, artist_ids, complete = fetch_saved_tracks(sp, limit=args.limit)
        previous = read_library(args.out) if args.out.exists() else []
        tracks = merge_previous(tracks, previous, complete)
        # Save before the slow genre lookups, so interrupting them loses no tracks.
        write_library(tracks, args.out)
        if not args.no_genres:
            add_genres(sp, tracks, artist_ids)
        write_library(tracks, args.out)
        print(f"Wrote {len(tracks)} tracks to {args.out}")
    elif args.cmd == "csv":
        tracks = read_library(args.path)
        write_library(tracks, args.out)
        print(f"Wrote {len(tracks)} tracks to {args.out}")
    elif args.cmd == "subset":
        # The subset is the evaluation set. A new sample would make old scores
        # and judgments useless for comparison, so don't replace it by accident.
        if args.out.exists() and not args.force:
            parser.exit(1, f"{args.out} already exists and earlier evaluation results depend "
                           "on it. Use --force to replace it.\n")
        tracks = read_library(args.library)
        subset = sample_subset(tracks, args.n, seed=args.seed)
        write_library(subset, args.out)
        print(f"Wrote {len(subset)} of {len(tracks)} tracks to {args.out}")


if __name__ == "__main__":
    main()
