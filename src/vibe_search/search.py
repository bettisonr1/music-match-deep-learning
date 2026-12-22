"""Phase 3b: search the clip index with a text query.

Usage:
    python -m vibe_search.search "rainy day jazz, slow and warm"
    python -m vibe_search.search "dreamy shoegaze" "angry punk" -k 5
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from vibe_search.embed import DEFAULT_INDEX, load_embedder
from vibe_search.library import DEFAULT_LIBRARY, Track, read_library


@dataclass
class Hit:
    track_id: str
    score: float


class Index:
    """All clip vectors in one matrix. With a few hundred (or a few thousand)
    tracks, brute-force search is a single matrix-vector product and takes
    microseconds, so there is no need for FAISS yet."""

    def __init__(self, track_ids: list[str], vectors: np.ndarray, model_name: str = ""):
        self.track_ids = list(track_ids)
        self.vectors = vectors
        self.model_name = model_name

    @classmethod
    def load(cls, path: Path) -> "Index":
        data = np.load(path)
        return cls(data["track_ids"].tolist(), data["vectors"], str(data["model_name"]))

    def restrict(self, track_ids) -> "Index":
        """The same index with only the given tracks in it."""
        keep = [i for i, t in enumerate(self.track_ids) if t in track_ids]
        return Index([self.track_ids[i] for i in keep], self.vectors[keep], self.model_name)

    def search(self, query_vec: np.ndarray, k: int = 10) -> list[Hit]:
        # Both sides are L2-normalised, so the dot product IS cosine similarity.
        scores = self.vectors @ query_vec
        top = np.argsort(-scores)[:k]
        return [Hit(self.track_ids[i], float(scores[i])) for i in top]


class Searcher:
    """Index + text encoder + track metadata, ready to answer queries.

    Only tracks listed in `tracks_path` can be found. One index can therefore
    serve both the whole library (search, app) and the fixed evaluation subset.
    """

    def __init__(self, index_path: Path = DEFAULT_INDEX, tracks_path: Path = DEFAULT_LIBRARY,
                 device: str | None = None):
        self.tracks: dict[str, Track] = {t.track_id: t for t in read_library(tracks_path)}
        self.index = Index.load(index_path).restrict(self.tracks)
        # Queries must be embedded by the same model that embedded the clips.
        self.embedder = load_embedder(self.index.model_name, device)

    def search(self, query: str, k: int = 10) -> list[Hit]:
        return self.index.search(self.embedder.embed_text([query])[0], k)

    def describe(self, hit: Hit) -> str:
        t = self.tracks.get(hit.track_id)
        return f"{t.artist} - {t.title}" if t else hit.track_id


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.search", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("queries", nargs="+")
    parser.add_argument("-k", type=int, default=10)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--tracks", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--device")
    args = parser.parse_args(argv)

    searcher = Searcher(args.index, args.tracks, args.device)
    for q in args.queries:
        print(f'\n"{q}"')
        for rank, hit in enumerate(searcher.search(q, args.k), 1):
            print(f"  {rank:2d}. {hit.score:.3f}  {searcher.describe(hit)}")


if __name__ == "__main__":
    main()
