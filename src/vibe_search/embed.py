"""Phase 3a: turn each audio clip into a vector with a pretrained CLAP model.

CLAP (Contrastive Language-Audio Pretraining) has two encoders, one for audio
and one for text, trained so that a clip and a caption describing it land close
together in a shared embedding space (same idea as CLIP for images). Once the
clips are embedded, searching by text is just "embed the query, find the
nearest clip vectors".

Usage:
    python -m vibe_search.embed                       # embeds every matched clip
                                                      # (clips already in the index are skipped)
    python -m vibe_search.embed --model laion/clap-htsat-unfused --out data/embeddings/clap-general.npz
    python -m vibe_search.embed --model models/mini-clap --out data/embeddings/mini-clap.npz

Needs ffmpeg on the PATH to decode .m4a/.mp3 (on a Mac: `brew install ffmpeg`).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import subprocess
from pathlib import Path

import numpy as np

from vibe_search.audio import MATCHES_CSV
from vibe_search.library import atomic_open

# LAION trained this checkpoint on music and speech, so it should understand
# genre / mood / instrument language better than the general-audio CLAP
# (laion/clap-htsat-unfused, trained mostly on sound effects). Comparing the
# two is a cheap first experiment.
#
# Avoid "laion/larger_clap_music": the weights in that Hugging Face repo give
# almost the same vector for every input (cosine ~0.99), so every query ties.
# See https://huggingface.co/laion/larger_clap_music/discussions/2
DEFAULT_MODEL = "laion/larger_clap_music_and_speech"
DEFAULT_INDEX = Path("data/embeddings/clap.npz")

SAMPLE_RATE = 48_000  # CLAP's audio encoder expects 48 kHz mono
CHUNK_S = 10.0        # CLAP was trained on 10 s windows
MIN_CHUNK_S = 3.0     # drop a trailing scrap shorter than this
SAVE_EVERY = 100      # clips between saves, so an interrupted run loses little


def pick_device() -> str:
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return "mps"
    return "cpu"


def load_audio(source: Path | bytes, sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode an audio file (a path, or the file's bytes) to a mono float32
    waveform at `sr` using ffmpeg."""
    in_memory = isinstance(source, bytes)
    cmd = ["ffmpeg", "-v", "error", "-i", "pipe:0" if in_memory else str(source),
           "-f", "f32le", "-ac", "1", "-ar", str(sr), "pipe:1"]
    out = subprocess.run(cmd, input=source if in_memory else None,
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, dtype=np.float32)


def chunk_waveform(wave: np.ndarray, sr: int = SAMPLE_RATE, chunk_s: float = CHUNK_S,
                   min_chunk_s: float = MIN_CHUNK_S) -> list[np.ndarray]:
    """Split a waveform into consecutive 10 s windows.

    Why chunk instead of letting the processor handle a 30 s clip? For clips
    longer than 10 s the processor either crops a *random* 10 s window (so the
    same clip embeds differently on each run) or uses a "fusion" mode that only
    some checkpoints were trained with. Embedding every 10 s window and
    averaging them is deterministic and uses the whole preview.
    """
    size = int(sr * chunk_s)
    chunks = [wave[i:i + size] for i in range(0, len(wave), size)]
    keep = [c for c in chunks if len(c) >= sr * min_chunk_s]
    return keep or chunks[:1]  # a very short clip still gets one chunk


def _features(out):
    """`get_*_features` returns a tensor in older transformers and a model
    output object in newer ones; accept both."""
    return out if hasattr(out, "shape") else out.pooler_output


def _l2_normalize(x: np.ndarray) -> np.ndarray:
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(min=1e-12)


class Clap:
    """Thin wrapper around the Hugging Face CLAP model for both modalities."""

    sample_rate = SAMPLE_RATE

    def __init__(self, model_name: str = DEFAULT_MODEL, device: str | None = None):
        import torch
        from transformers import ClapModel, ClapProcessor

        self.torch = torch
        self.model_name = model_name
        self.device = device or pick_device()
        self.processor = ClapProcessor.from_pretrained(model_name)
        self.model = ClapModel.from_pretrained(model_name).to(self.device).eval()

    def embed_text(self, texts: list[str]) -> np.ndarray:
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            feats = _features(self.model.get_text_features(**inputs))
        return _l2_normalize(feats.float().cpu().numpy())

    def embed_audio(self, wave: np.ndarray) -> np.ndarray:
        """One vector per clip: the mean of its normalised chunk embeddings."""
        chunks = chunk_waveform(wave)
        inputs = self.processor(audio=chunks, sampling_rate=SAMPLE_RATE,
                                return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with self.torch.no_grad():
            feats = _features(self.model.get_audio_features(**inputs))
        chunk_vecs = _l2_normalize(feats.float().cpu().numpy())
        # Similarity is measured by cosine, so normalise again after averaging.
        return _l2_normalize(chunk_vecs.mean(axis=0))


def load_embedder(name: str, device: str | None = None):
    """CLAP by its Hugging Face name, or our own model by its folder."""
    if (Path(name) / "mini_clap.pt").exists():
        from vibe_search.model import MiniClapEmbedder

        return MiniClapEmbedder(name, device)
    return Clap(name, device)


def check_spread(vectors: np.ndarray) -> float:
    """Mean cosine similarity between different clips.

    A healthy embedding space spreads clips out (typically well below 0.9).
    If every clip is ~identical the model is broken or untrained and search
    results will be meaningless, so it is worth a loud warning.
    """
    if len(vectors) < 2:
        return 0.0
    sims = vectors @ vectors.T
    mean = float(sims[np.triu_indices(len(vectors), 1)].mean())
    if mean > 0.98:
        print(f"WARNING: clips are nearly identical (mean cosine {mean:.3f}); "
              "this model's embeddings look collapsed.")
    return mean


def matched_clips(matches_csv: Path) -> list[tuple[str, Path]]:
    with open(matches_csv, newline="", encoding="utf-8") as f:
        return [(r["track_id"], Path(r["audio_path"])) for r in csv.DictReader(f)
                if r["status"] == "matched" and r["audio_path"]]


def weights_id(model_name: str) -> str:
    """A hash of the weights if the model is a local folder, else "".

    A model we train ourselves keeps its folder name when it is retrained, but
    its old vectors are then meaningless: vectors are only comparable when the
    exact same weights made them. The name alone can't tell us that.
    """
    folder = Path(model_name)
    if not folder.is_dir():
        return ""
    digest = hashlib.sha256()
    for path in sorted(p for p in folder.iterdir() if p.is_file()):
        with open(path, "rb") as f:
            digest.update(hashlib.file_digest(f, "sha256").digest())
    return digest.hexdigest()


def save_index(path: Path, track_ids: list[str], vectors: np.ndarray, model_name: str,
               weights: str = "") -> None:
    # Passing an open file also stops NumPy from adding its own ".npz" suffix.
    with atomic_open(path, "wb") as f:
        np.savez(f, track_ids=np.array(track_ids), vectors=vectors.astype(np.float32),
                 model_name=np.array(model_name), weights=np.array(weights))


def load_reusable(path: Path, model_name: str, weights: str = "") -> dict[str, np.ndarray]:
    """Vectors already in the index, if this same model made them."""
    if not path.exists():
        return {}
    data = np.load(path)
    saved_weights = str(data["weights"]) if "weights" in data else ""
    if (str(data["model_name"]), saved_weights) != (model_name, weights):
        print(f"{path} was made by a different model or version; embedding every clip again")
        return {}
    return dict(zip(data["track_ids"].tolist(), data["vectors"]))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.embed", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matches", type=Path, default=MATCHES_CSV)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--out", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--rebuild", action="store_true",
                        help="embed every clip again, even those already in the index")
    args = parser.parse_args(argv)

    weights = weights_id(args.model)
    vectors = {} if args.rebuild else load_reusable(args.out, args.model, weights)
    matched = matched_clips(args.matches)
    clips = [(track_id, path) for track_id, path in matched if track_id not in vectors]
    print(f"{len(matched)} clips: {len(matched) - len(clips)} already embedded, {len(clips)} to go")
    if not clips:
        return
    embedder = load_embedder(args.model, args.device)
    print(f"Embedding {len(clips)} clips with {args.model} on {embedder.device}")

    def save():
        if vectors:
            save_index(args.out, list(vectors), np.stack(list(vectors.values())), args.model,
                       weights)

    try:
        for i, (track_id, path) in enumerate(clips, 1):
            if not path.exists():
                print(f"  missing file, skipped: {path}")
                continue
            try:
                wave = load_audio(path, embedder.sample_rate)
            except subprocess.CalledProcessError as e:
                print(f"  could not decode {path}: {e.stderr.decode(errors='ignore')[:200]}")
                continue
            if not len(wave):
                print(f"  no audio in file, skipped: {path}")
                continue
            vectors[track_id] = embedder.embed_audio(wave)
            if i % 25 == 0:
                print(f"  {i}/{len(clips)}")
            if i % SAVE_EVERY == 0:
                save()
    except KeyboardInterrupt:
        save()
        print("\nPaused. Run the same command to carry on.")
        return

    save()
    if not vectors:
        parser.exit(1, "No clips could be embedded.\n")
    matrix = np.stack(list(vectors.values()))
    print(f"Saved {len(vectors)} vectors of size {matrix.shape[1]} to {args.out}")
    print(f"Mean cosine similarity between clips: {check_spread(matrix):.3f}")


if __name__ == "__main__":
    main()
