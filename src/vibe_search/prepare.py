"""Step 3a: download the captioned training data and turn it into spectrograms.

    python -m vibe_search.prepare                 # everything (run this on Colab)
    python -m vibe_search.prepare --limit 200     # quick trial, one file per split

Two public datasets, with two different jobs:

* LP-MusicCaps-MTT: TRAINING (and validation). About 21,600 clips of 29 s from
  MagnaTagATune. People tagged the clips ("guitar, slow, male vocal"); an LLM
  then wrote captions from the tags. Plenty of data, but the captions never
  "heard" the music, so some details are invented. That is label noise.
* Song Describer: final TEST only. 546 tracks with captions written by people
  who listened. Its authors made it for evaluation and it is far too small to
  train on, so we keep it unseen. It gives an honest score, and one we can also
  compute for CLAP. `vibe_search.retrieval` downloads it when it needs it.

Decoding mp3s and computing spectrograms is slow and never changes, so we do it
once and training just reads the result from disk.
"""

from __future__ import annotations

import argparse
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from vibe_search.embed import load_audio, pick_device
from vibe_search.mel import N_MELS, SAMPLE_RATE

DATA_DIR = Path("data/train")
SPLITS = ("train", "valid", "test")

# Dataset versions are pinned so that a re-run months from now sees the same data.
AUDIO_REPO = ("AndreiBlahovici/LP-MusicCaps-MTT", "09c6a988769b603517da6c3de3c8420543e1322a")
CAPTION_REPO = ("seungheondoh/LP-MusicCaps-MTT", "64c5d14e25b8919c98e58f1e048eb470ba702933")
SDD_REPO = ("renumics/song-describer-dataset", "dc39062efec7515add304b98a54da2948709a808")

CAPTION_FIELDS = ("caption_writing", "caption_summary", "caption_paraphrase")


def repo_parquets(repo: tuple[str, str], prefix: str) -> list[str]:
    from huggingface_hub import list_repo_files

    name, revision = repo
    files = list_repo_files(name, repo_type="dataset", revision=revision)
    return sorted(f for f in files if f.startswith(f"data/{prefix}-") and f.endswith(".parquet"))


def fetch(repo: tuple[str, str], filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo[0], filename, repo_type="dataset", revision=repo[1])


def captions_for(row: dict) -> list[str]:
    """All the texts that describe one clip. Training picks one at random each
    epoch, which is a cheap form of text augmentation.

    The comma-joined tags go in as a caption too: they are what people really
    said about the clip, and they look like the short queries we type
    ("jazz, piano, slow"), unlike the LLM's long sentences.
    """
    captions = [row[f].strip() for f in CAPTION_FIELDS if row[f] and row[f].strip()]
    if row["tag_top188"]:
        captions.append(", ".join(row["tag_top188"]))
    return captions


def mtt_clips(split: str, files: int | None):
    """Yield (key, mp3 bytes, captions) by joining the audio copy to the captions."""
    import pyarrow.parquet as pq

    captions = {}
    for name in repo_parquets(CAPTION_REPO, split):
        columns = ["path", "tag_top188", *CAPTION_FIELDS]
        for row in pq.read_table(fetch(CAPTION_REPO, name), columns=columns).to_pylist():
            captions[row["path"].split("/")[-1]] = captions_for(row)
    for name in repo_parquets(AUDIO_REPO, split)[:files]:
        for batch in pq.ParquetFile(fetch(AUDIO_REPO, name)).iter_batches(64, columns=["audio"]):
            for row in batch.to_pylist():
                key = row["audio"]["path"].split("/")[-1]
                if captions.get(key):
                    yield key, row["audio"]["bytes"], captions[key]


def song_describer_clips(files: int | None):
    """Yield (track id, mp3 bytes, captions). A track with several captions
    repeats its audio in every row, so gather the captions first."""
    import pyarrow.parquet as pq

    paths = [fetch(SDD_REPO, f) for f in repo_parquets(SDD_REPO, "train")[:files]]
    captions: dict[int, list[str]] = {}
    for path in paths:
        for row in pq.read_table(path, columns=["track_id", "caption"]).to_pylist():
            captions.setdefault(row["track_id"], []).append(row["caption"].strip())
    done = set()
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(16, columns=["track_id", "path"]):
            for row in batch.to_pylist():
                if row["track_id"] not in done:
                    done.add(row["track_id"])
                    yield str(row["track_id"]), row["path"]["bytes"], captions[row["track_id"]]


def batched_decode(clips, pool: ThreadPoolExecutor, size: int = 32):
    """Decode several mp3s at once. Threads are enough: ffmpeg does the work in
    its own process, so Python's global lock doesn't matter."""
    def decode(clip):
        key, data, captions = clip
        try:
            return key, load_audio(data, SAMPLE_RATE), captions
        except subprocess.CalledProcessError:
            return key, None, captions

    batch = []
    for clip in clips:
        batch.append(clip)
        if len(batch) == size:
            yield from pool.map(decode, batch)
            batch = []
    yield from pool.map(decode, batch)


def prepare_split(split: str, out: Path, limit: int | None, device: str) -> None:
    import torch

    from vibe_search.mel import FRAME_LEN, LogMel

    index_path = out / f"{split}.json"
    if index_path.exists():
        print(f"{split}: already prepared, skipping (delete {index_path} to redo)")
        return
    out.mkdir(parents=True, exist_ok=True)
    clips = mtt_clips(split, files=1 if limit else None)
    log_mel = LogMel().to(device)

    # Clips differ in length, so all spectrograms go end to end in one big file
    # and the index records where each begins. float16 halves the size; a
    # log-mel value needs nowhere near 32 bits.
    items, offset, bad = [], 0, 0
    with open(out / f"{split}.mel", "wb") as f, ThreadPoolExecutor(8) as pool:
        for key, wave, captions in batched_decode(clips, pool):
            if limit and len(items) >= limit:
                break
            if wave is None or len(wave) < FRAME_LEN:
                bad += 1
                continue
            mel = log_mel(torch.tensor(wave, device=device)[None])[0].cpu().numpy()
            f.write(mel.astype(np.float16).tobytes())
            items.append({"key": key, "offset": offset, "frames": len(mel), "captions": captions})
            offset += len(mel)
            if len(items) % 1000 == 0:
                print(f"  {split}: {len(items)} clips", flush=True)
    # Written last, so an interrupted run never looks finished.
    index_path.write_text(json.dumps(items))
    print(f"{split}: {len(items)} clips, {offset / 360_000:.1f} hours of audio"
          + (f", {bad} could not be decoded" if bad else ""))


class ClipStore:
    """Read-only access to one prepared split. The spectrogram file is memory
    mapped: the OS loads just the parts we touch, so 12 GB of training data
    works on a machine with 12 GB of RAM."""

    def __init__(self, split: str, data_dir: Path = DATA_DIR):
        self.items = json.loads((data_dir / f"{split}.json").read_text())
        self._mels = np.memmap(data_dir / f"{split}.mel", dtype=np.float16, mode="r"
                               ).reshape(-1, N_MELS)

    def __len__(self) -> int:
        return len(self.items)

    def captions(self, i: int) -> list[str]:
        return self.items[i]["captions"]

    def mel(self, i: int):
        import torch

        item = self.items[i]
        piece = self._mels[item["offset"]:item["offset"] + item["frames"]]
        return torch.from_numpy(np.array(piece, dtype=np.float32))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.prepare", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--splits", nargs="+", choices=SPLITS,
                        default=["train", "valid"])
    parser.add_argument("--limit", type=int, help="clips per split, for a quick trial")
    parser.add_argument("--device")
    args = parser.parse_args(argv)
    for split in args.splits:
        prepare_split(split, args.out, args.limit, args.device or pick_device())


if __name__ == "__main__":
    main()
