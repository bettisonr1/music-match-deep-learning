"""Phase 5 (early): measure search quality with hand-judged precision@10.

There is no ground truth for "does this track fit 'rainy day jazz'?", so you
judge it yourself, once per (query, track) pair. Judgements are stored by pair,
not by model, so when a second model returns a track you already judged you
don't judge it again. That keeps comparisons between models cheap and fair.

Workflow:
    # 1. Run every query in eval/queries.txt and add new pairs to the judging sheet
    python -m vibe_search.evaluate run --name clap-music

    # 2. Open data/judgments.csv and put 1 (fits) or 0 (doesn't) in `relevant`

    # 3. Score the run
    python -m vibe_search.evaluate score --name clap-music

    # 4. Compare two scored runs on the queries you fully judged for both
    python -m vibe_search.evaluate compare clap-music mini-clap

Step 2 can also be done interactively, which is much faster than editing the CSV:
    python -m vibe_search.evaluate judge
It plays each unjudged clip and takes one keypress (1 / 0 / r replay / s skip / q quit).
"""

from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

from vibe_search.embed import DEFAULT_INDEX
from vibe_search.library import DEFAULT_SUBSET

QUERIES = Path("eval/queries.txt")
JUDGMENTS = Path("data/judgments.csv")
RUNS_DIR = Path("data/eval_runs")
K = 10

AUDIO_DIR = Path("data/audio")

JUDGMENT_COLUMNS = ["query", "track_id", "artist", "title", "relevant"]


def read_queries(path: Path) -> list[str]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [ln.strip() for ln in lines if ln.strip() and not ln.lstrip().startswith("#")]


def read_judgments(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        return {(r["query"], r["track_id"]): r for r in csv.DictReader(f)}


def write_judgments(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Sorted by query so all the pairs for one query sit together while judging.
    rows = sorted(rows, key=lambda r: (r["query"], r["artist"], r["title"]))
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=JUDGMENT_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def precision_at_k(ranked_ids: list[str], labels: dict[str, str], k: int = K):
    """Return (precision, number of unjudged results in the top k).

    Unjudged results count as not relevant, so precision is a lower bound until
    every pair is judged. Dividing by k (not by the number returned) means a
    library too small to fill the top k is penalised, which is the honest choice.
    """
    top = ranked_ids[:k]
    relevant = sum(labels.get(t, "").strip() == "1" for t in top)
    unjudged = sum(labels.get(t, "").strip() not in ("0", "1") for t in top)
    return relevant / k, unjudged


def cmd_run(args) -> None:
    from vibe_search.search import Searcher

    searcher = Searcher(args.index, args.tracks, args.device)
    # Precision depends on which tracks can be found, so two runs are only
    # comparable if they searched the same ones: by default the fixed subset.
    print(f"Searching {len(searcher.index.track_ids)} tracks from {args.tracks}")
    queries = read_queries(args.queries)
    judgments = read_judgments(args.judgments)
    run_rows, added = [], 0
    for q in queries:
        for rank, hit in enumerate(searcher.search(q, K), 1):
            run_rows.append({"query": q, "rank": rank, "track_id": hit.track_id,
                             "score": f"{hit.score:.4f}"})
            if (q, hit.track_id) not in judgments:
                t = searcher.tracks.get(hit.track_id)
                judgments[(q, hit.track_id)] = {
                    "query": q, "track_id": hit.track_id, "relevant": "",
                    "artist": t.artist if t else "", "title": t.title if t else "",
                }
                added += 1

    run_path = args.runs_dir / f"{args.name}.csv"
    run_path.parent.mkdir(parents=True, exist_ok=True)
    with open(run_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "rank", "track_id", "score"])
        writer.writeheader()
        writer.writerows(run_rows)
    write_judgments(list(judgments.values()), args.judgments)
    print(f"Ran {len(queries)} queries -> {run_path}")
    print(f"Added {added} new pairs to judge in {args.judgments}")


def score_run(name: str, args) -> dict[str, tuple[float, int]]:
    """{query: (precision@10, unjudged results)} for one saved run."""
    ranked: dict[str, list[str]] = {}
    with open(args.runs_dir / f"{name}.csv", newline="", encoding="utf-8") as f:
        for r in sorted(csv.DictReader(f), key=lambda r: int(r["rank"])):
            ranked.setdefault(r["query"], []).append(r["track_id"])

    labels: dict[str, dict[str, str]] = {}
    for (q, tid), r in read_judgments(args.judgments).items():
        labels.setdefault(q, {})[tid] = r["relevant"]
    return {q: precision_at_k(ids, labels.get(q, {})) for q, ids in ranked.items()}


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def cmd_score(args) -> None:
    scores = score_run(args.name, args)
    print(f"{'P@10':>5}  {'unjudged':>8}  query")
    for q, (p, unjudged) in scores.items():
        print(f"{p:5.2f}  {unjudged:8d}  {q}")
    judged = [p for p, unjudged in scores.values() if unjudged == 0]
    print(f"\nMean P@10 for {args.name}: {mean(judged):.3f} over the {len(judged)} "
          f"fully judged queries (of {len(scores)})")


def cmd_compare(args) -> None:
    """Two means are only comparable over the same queries, so use just those
    where every result of both runs has been judged.

    P@10 is also capped by the library: with 2 reggae tracks, no model can score
    above 0.2 on "reggae". So a second mean leaves out queries with fewer than
    --min-fits known matches. "Known" means judged 1 in ANY run, so it can miss
    tracks that no model has found yet.
    """
    a, b = score_run(args.a, args), score_run(args.b, args)
    shared = [q for q in a if q in b and a[q][1] == 0 and b[q][1] == 0]
    fits = dict.fromkeys(shared, 0)
    for (q, _), row in read_judgments(args.judgments).items():
        if q in fits and row["relevant"].strip() == "1":
            fits[q] += 1

    print(f"{args.a:>12.12}  {args.b:>12.12}  {'known fits':>10}  query")
    for q in shared:
        print(f"{a[q][0]:12.2f}  {b[q][0]:12.2f}  {fits[q]:10d}  {q}")
    enough = [q for q in shared if fits[q] >= args.min_fits]
    for queries, label in ((shared, "queries judged for both"),
                           (enough, f"of those with at least {args.min_fits} known fits")):
        print(f"{mean([a[q][0] for q in queries]):12.3f}  {mean([b[q][0] for q in queries]):12.3f}  "
              f"MEAN over {len(queries)} {label}")
    if len(shared) < len(a):
        print(f"({len(a) - len(shared)} queries left out: results still unjudged)")


def pending_rows(judgments: dict[tuple[str, str], dict]) -> list[dict]:
    """Rows with no 0/1 label yet, in the same order as the sheet (grouped by query)."""
    rows = [r for r in judgments.values() if r["relevant"].strip() not in ("0", "1")]
    return sorted(rows, key=lambda r: (r["query"], r["artist"], r["title"]))


def find_clip(track_id: str, audio_dir: Path = AUDIO_DIR) -> Path | None:
    # The clip extension depends on the source (Deezer = mp3, iTunes = m4a).
    return next(iter(sorted(audio_dir.glob(f"{track_id}.*"))), None)


def read_key() -> str:
    """Read one keypress without waiting for Enter (macOS/Linux terminals)."""
    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setcbreak(fd)
        return sys.stdin.read(1).lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def play(clip: Path) -> subprocess.Popen:
    # afplay ships with macOS; it runs in the background so a keypress can cut it short.
    return subprocess.Popen(["afplay", str(clip)], stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


def cmd_judge(args) -> None:
    judgments = read_judgments(args.judgments)
    todo = pending_rows(judgments)
    if args.query:
        todo = [r for r in todo if args.query.lower() in r["query"].lower()]
    if not todo:
        print("Nothing left to judge.")
        return
    print(f"{len(todo)} pairs to judge.  1 = fits   0 = doesn't   r = replay   s = skip   q = quit\n")

    done, i, last_query = 0, 0, None
    while i < len(todo):
        row = todo[i]
        if row["query"] != last_query:
            last_query = row["query"]
            print(f"\n=== {last_query} ===")
        clip = find_clip(row["track_id"], args.audio_dir)
        print(f"[{i + 1}/{len(todo)}] {row['artist']} - {row['title']}", end="  ", flush=True)
        proc = play(clip) if clip else None
        if not clip:
            print("(no clip found, judge from memory)", end="  ", flush=True)
        key = ""
        while key not in ("1", "0", "s", "q"):
            key = read_key()
            if key == "r" and clip:
                proc.terminate()
                proc = play(clip)
        if proc:
            proc.terminate()
        print(key)
        if key == "q":
            break
        if key in ("1", "0"):
            row["relevant"] = key
            done += 1
            # Save after every answer so quitting or a crash never loses work.
            write_judgments(list(judgments.values()), args.judgments)
        i += 1
    print(f"\nJudged {done} pairs. Run `evaluate score` when you're finished.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.evaluate", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "score", "compare"):
        p = sub.add_parser(name)
        if name == "compare":
            p.add_argument("a")
            p.add_argument("b")
            p.add_argument("--min-fits", type=int, default=5,
                           help="also report the mean over queries with this many known matches")
        else:
            p.add_argument("--name", default="clap-music", help="label for this model/config")
        p.add_argument("--judgments", type=Path, default=JUDGMENTS)
        p.add_argument("--runs-dir", type=Path, default=RUNS_DIR)
        if name == "run":
            p.add_argument("--queries", type=Path, default=QUERIES)
            p.add_argument("--index", type=Path, default=DEFAULT_INDEX)
            p.add_argument("--tracks", type=Path, default=DEFAULT_SUBSET)
            p.add_argument("--device")
    judge = sub.add_parser("judge", help="listen to unjudged clips and label them with a keypress")
    judge.add_argument("--judgments", type=Path, default=JUDGMENTS)
    judge.add_argument("--audio-dir", type=Path, default=AUDIO_DIR)
    judge.add_argument("--query", help="only judge queries containing this text")
    args = parser.parse_args(argv)
    commands = {"run": cmd_run, "score": cmd_score, "compare": cmd_compare, "judge": cmd_judge}
    commands[args.cmd](args)


if __name__ == "__main__":
    main()
