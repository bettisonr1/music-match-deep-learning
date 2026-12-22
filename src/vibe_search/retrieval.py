"""Step 3d: score any model on Song Describer with Recall@K.

    python -m vibe_search.retrieval laion/larger_clap_music_and_speech
    python -m vibe_search.retrieval models/mini-clap

Precision@10 on your own library needs you to judge results by hand. Here the
right answer is known (each caption was written for one track), so scoring is
automatic: search all 546 tracks with each caption and see where its own track
comes in the ranking.

Recall@10 = the share of captions whose track made the top 10. It is a harsh
measure, because "calm piano piece" fits many tracks and only one counts, so
compare models with each other rather than with 100%.
"""

from __future__ import annotations

import argparse

import numpy as np


def ranks(text_vecs: np.ndarray, audio_vecs: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """For each caption, the position (1 = best) of its own clip `truth[i]`.
    A tie counts against the model, so one that scores everything equally
    comes last rather than first."""
    scores = text_vecs @ audio_vecs.T
    own = scores[np.arange(len(truth)), truth][:, None]
    return (scores >= own).sum(axis=1)


def retrieval_metrics(text_vecs, audio_vecs, truth) -> dict[str, float]:
    r = ranks(np.asarray(text_vecs), np.asarray(audio_vecs), np.asarray(truth))
    return {"R@1": float((r <= 1).mean()), "R@5": float((r <= 5).mean()),
            "R@10": float((r <= 10).mean()), "median_rank": float(np.median(r))}


def score_song_describer(model_name: str, device: str | None = None, files: int | None = None) -> dict:
    from vibe_search.embed import load_audio, load_embedder
    from vibe_search.prepare import song_describer_clips

    embedder = load_embedder(model_name, device)
    audio_vecs, captions, truth = [], [], []
    for _, data, texts in song_describer_clips(files):
        captions += texts
        truth += [len(audio_vecs)] * len(texts)
        audio_vecs.append(embedder.embed_audio(load_audio(data, embedder.sample_rate)))
        if len(audio_vecs) % 100 == 0:
            print(f"  {len(audio_vecs)} tracks", flush=True)
    text_vecs = np.concatenate([embedder.embed_text(captions[i:i + 64])
                                for i in range(0, len(captions), 64)])
    metrics = retrieval_metrics(text_vecs, np.stack(audio_vecs), truth)
    return {"model": model_name, "tracks": len(audio_vecs), "captions": len(captions),
            **metrics, "R@10_if_guessing": min(1.0, 10 / len(audio_vecs))}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.retrieval", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="Hugging Face CLAP name, or a folder saved by vibe_search.train")
    parser.add_argument("--device")
    parser.add_argument("--files", type=int, help="use only the first N data files, for a quick trial")
    args = parser.parse_args(argv)
    for key, value in score_song_describer(args.model, args.device, args.files).items():
        print(f"{key:>18}: {value:.3f}" if isinstance(value, float) else f"{key:>18}: {value}")


if __name__ == "__main__":
    main()
