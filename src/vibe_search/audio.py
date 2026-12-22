"""Phase 2: find a legal 30-second preview clip for each track.

Spotify gives no audio, so for each track we search Deezer and then the iTunes
Search API, pick the best-matching result, and cache its preview clip in
`data/audio/`. Both APIs are free, need no key, and are used here for personal,
non-commercial use only.

Every decision is logged to `data/matches.csv` so mismatches can be spot-checked.

Usage:
    python -m vibe_search.audio                              # match data/subset.csv
    python -m vibe_search.audio --tracks data/library.csv    # the whole library
    python -m vibe_search.audio --limit 10                   # quick trial run

Safe to stop with Ctrl-C at any time: the same command carries on where it left off.
"""

from __future__ import annotations

import argparse
import csv
import re
import time
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

import requests

from vibe_search.library import DEFAULT_SUBSET, Track, atomic_open, read_library

AUDIO_DIR = Path("data/audio")
MATCHES_CSV = Path("data/matches.csv")

ITUNES_URL = "https://itunes.apple.com/search"
DEEZER_URL = "https://api.deezer.com/search"

# iTunes allows roughly 20 searches a minute; stay under it.
ITUNES_DELAY_S = 3.2
DEEZER_DELAY_S = 0.2

# Deezer first: it allows 50 requests per 5 seconds, so a library of thousands
# takes minutes instead of hours. iTunes then only sees what Deezer couldn't match.
SOURCES = ("deezer", "itunes")

THROTTLE_WAITS_S = (15, 60)  # pauses before retrying when an API says "slow down"
MAX_FAILURES_IN_A_ROW = 10   # then assume we are offline or blocked, and stop

# A candidate must clear all three to be accepted. Tuned to prefer "no clip"
# over "wrong song", since a wrong clip silently poisons the search index.
MIN_TITLE_SIM = 0.8
MIN_ARTIST_SIM = 0.7
MIN_SCORE = 0.8

MATCH_COLUMNS = [
    "track_id", "title", "artist", "status", "source", "matched_title",
    "matched_artist", "score", "duration_diff_s", "audio_path", "preview_url",
]


@dataclass
class Candidate:
    source: str  # "itunes" or "deezer"
    title: str
    artist: str
    duration_ms: int | None
    preview_url: str


# --- Matching -----------------------------------------------------------------

_BRACKETS = re.compile(r"[\(\[].*?[\)\]]")
# Spotify style suffixes such as "Song - Remastered 2011" or "Song - Live at X"
_DASH_SUFFIX = re.compile(r"\s+-\s+.*$")
_FEAT = re.compile(r"\b(feat|ft|featuring)\b\.?.*$")
_NON_ALNUM = re.compile(r"[^a-z0-9 ]+")


def normalize(text: str) -> str:
    """Reduce a title or artist name to a comparable core.

    Different stores label the same recording differently ("(2011 Remaster)",
    "- Single Version", "feat. X", accents), so we strip those before comparing.
    """
    text = unicodedata.normalize("NFKD", text)
    text = "".join(c for c in text if not unicodedata.combining(c)).lower()
    text = _BRACKETS.sub(" ", text)
    text = _DASH_SUFFIX.sub("", text)
    text = _FEAT.sub("", text)
    text = text.replace("&", " and ")
    text = _NON_ALNUM.sub(" ", text)
    return " ".join(text.split())


def similarity(a: str, b: str) -> float:
    """0..1 similarity of two strings after normalisation."""
    a, b = normalize(a), normalize(b)
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    return SequenceMatcher(None, a, b).ratio()


def score_candidate(track: Track, cand: Candidate) -> tuple[float, float, float, float | None]:
    """Return (score, title_sim, artist_sim, duration_diff_seconds).

    Duration is a weak tiebreak: it helps pick the studio version over a live
    or extended one, but stores often report slightly different lengths.
    """
    title_sim = similarity(track.title, cand.title)
    artist_sim = similarity(track.artist, cand.artist)
    diff_s = None
    duration_score = 0.5  # neutral when either side has no duration
    if track.duration_ms and cand.duration_ms:
        diff_s = abs(track.duration_ms - cand.duration_ms) / 1000
        duration_score = max(0.0, 1.0 - diff_s / 30.0)
    score = 0.5 * title_sim + 0.4 * artist_sim + 0.1 * duration_score
    return score, title_sim, artist_sim, diff_s


def best_match(track: Track, candidates: list[Candidate]):
    """Pick the highest-scoring acceptable candidate, or None."""
    best = None
    for cand in candidates:
        score, t_sim, a_sim, diff_s = score_candidate(track, cand)
        if t_sim < MIN_TITLE_SIM or a_sim < MIN_ARTIST_SIM or score < MIN_SCORE:
            continue
        if best is None or score > best[1]:
            best = (cand, score, diff_s)
    return best


# --- API clients ----------------------------------------------------------------

def parse_itunes(payload: dict) -> list[Candidate]:
    return [
        Candidate("itunes", r.get("trackName", ""), r.get("artistName", ""),
                  r.get("trackTimeMillis"), r["previewUrl"])
        for r in payload.get("results", [])
        if r.get("kind") == "song" and r.get("previewUrl")
    ]


def parse_deezer(payload: dict) -> list[Candidate]:
    return [
        Candidate("deezer", r.get("title", ""), (r.get("artist") or {}).get("name", ""),
                  r["duration"] * 1000 if r.get("duration") else None, r["preview"])
        for r in payload.get("data", [])
        if r.get("preview")
    ]


def get_json(session: requests.Session, url: str, params: dict) -> dict:
    """GET a search API, pausing and retrying when it says we are too fast."""
    for wait in (*THROTTLE_WAITS_S, None):
        resp = session.get(url, params=params, timeout=20)
        payload = {}
        throttled = resp.status_code in (403, 429)  # iTunes uses either
        if not throttled:
            resp.raise_for_status()
            payload = resp.json()
            # Deezer reports errors inside a normal 200 response. Without this
            # check, "quota exceeded" (code 4) would look like "no such song".
            error = payload.get("error")
            throttled = bool(error) and error.get("code") == 4
            if error and not throttled:
                raise requests.RequestException(f"API error: {error}")
        if not throttled:
            return payload
        if wait is not None:
            print(f"    asked to slow down; waiting {wait}s...")
            time.sleep(wait)
    raise requests.RequestException("still rate limited after waiting")


def search_itunes(session: requests.Session, track: Track, country: str) -> list[Candidate]:
    params = {"term": f"{track.artist} {normalize(track.title)}", "entity": "song",
              "limit": 10, "country": country}
    payload = get_json(session, ITUNES_URL, params)
    time.sleep(ITUNES_DELAY_S)
    return parse_itunes(payload)


def search_deezer(session: requests.Session, track: Track) -> list[Candidate]:
    # Deezer's advanced syntax first; a plain query catches odd spellings.
    queries = [f'artist:"{track.artist}" track:"{normalize(track.title)}"',
               f"{track.artist} {normalize(track.title)}"]
    for q in queries:
        payload = get_json(session, DEEZER_URL, {"q": q, "limit": 10})
        time.sleep(DEEZER_DELAY_S)
        cands = parse_deezer(payload)
        if cands:
            return cands
    return []


def download(session: requests.Session, url: str, dest: Path) -> None:
    """Save a preview clip. Deezer preview URLs are signed and expire, so we
    always download straight after searching rather than storing URLs for later."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    resp = session.get(url, timeout=30)
    resp.raise_for_status()
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(resp.content)
    tmp.rename(dest)


# --- Pipeline -------------------------------------------------------------------

EXTENSIONS = {"itunes": ".m4a", "deezer": ".mp3"}


def match_track(session, track: Track, audio_dir: Path, country: str) -> dict:
    row = {c: "" for c in MATCH_COLUMNS}
    row.update(track_id=track.track_id, title=track.title, artist=track.artist,
               status="unmatched")
    for source in SOURCES:
        try:
            cands = (search_itunes(session, track, country) if source == "itunes"
                     else search_deezer(session, track))
        except requests.RequestException as e:
            print(f"    {source} error: {e}")
            row["status"] = "error"
            continue
        found = best_match(track, cands)
        if not found:
            continue
        cand, score, diff_s = found
        dest = audio_dir / f"{track.track_id}{EXTENSIONS[source]}"
        try:
            download(session, cand.preview_url, dest)
        except requests.RequestException as e:
            print(f"    download error: {e}")
            row["status"] = "error"
            continue
        row.update(status="matched", source=source, matched_title=cand.title,
                   matched_artist=cand.artist, score=f"{score:.3f}",
                   duration_diff_s="" if diff_s is None else f"{diff_s:.1f}",
                   audio_path=str(dest), preview_url=cand.preview_url)
        return row
    return row


def load_previous(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {r["track_id"]: r for r in csv.DictReader(f)}


def write_matches(rows: list[dict], path: Path) -> None:
    with atomic_open(path, newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MATCH_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def is_done(row: dict | None, retry_unmatched: bool = False) -> bool:
    """Can this earlier result be kept? Errors never can: they are always retried."""
    if row is None:
        return False
    if row["status"] == "matched":
        return Path(row["audio_path"]).exists()
    return row["status"] == "unmatched" and not retry_unmatched


def report(rows: list[dict]) -> None:
    matched = [r for r in rows if r["status"] == "matched"]
    rate = len(matched) / len(rows) if rows else 0.0
    by_source = {s: sum(r["source"] == s for r in matched) for s in EXTENSIONS}
    print(f"\nMatched {len(matched)}/{len(rows)} tracks ({rate:.0%}). By source: {by_source}")
    print(f"Unmatched: {sum(r['status'] == 'unmatched' for r in rows)}, "
          f"errors: {sum(r['status'] == 'error' for r in rows)}")
    shaky = sorted(matched, key=lambda r: float(r["score"]))[:10]
    if shaky:
        print("\nLowest-confidence matches, worth a listen:")
        for r in shaky:
            print(f"  {r['score']}  {r['artist']} - {r['title']}  ->  "
                  f"{r['matched_artist']} - {r['matched_title']} ({r['source']})")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.audio", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracks", type=Path, default=DEFAULT_SUBSET)
    parser.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    parser.add_argument("--matches", type=Path, default=MATCHES_CSV)
    parser.add_argument("--country", default="GB", help="iTunes store country code")
    parser.add_argument("--limit", type=int, help="only process the first N tracks")
    parser.add_argument("--retry", action="store_true",
                        help="search again for tracks that were unmatched last time")
    args = parser.parse_args(argv)

    tracks = read_library(args.tracks)[: args.limit]
    # Every result so far, including tracks outside this list: the subset and the
    # full library share one matches file, and neither run may drop the other's rows.
    results = load_previous(args.matches)
    todo = [t for t in tracks if not is_done(results.get(t.track_id), args.retry)]
    # New tracks first, so a few that fail every time can't hold up the rest.
    todo.sort(key=lambda t: t.track_id in results)
    print(f"{len(tracks)} tracks: {len(tracks) - len(todo)} already done, {len(todo)} to go")

    session = requests.Session()
    session.headers["User-Agent"] = "vibe-search/0.1 (personal project)"
    failures = 0
    try:
        for i, track in enumerate(todo, 1):
            print(f"[{i}/{len(todo)}] {track.artist} - {track.title}")
            row = match_track(session, track, args.audio_dir, args.country)
            results[track.track_id] = row
            write_matches(list(results.values()), args.matches)
            failures = failures + 1 if row["status"] == "error" else 0
            if failures == MAX_FAILURES_IN_A_ROW:
                print(f"\nSTOPPED: {failures} errors in a row. Check your connection, then run "
                      "the same command to carry on.")
                break
    except KeyboardInterrupt:
        print("\nPaused. Run the same command to carry on.")
    report([results[t.track_id] for t in tracks if t.track_id in results])


if __name__ == "__main__":
    main()
