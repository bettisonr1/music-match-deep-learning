"""Step 3c: train the mini-CLAP in two stages.

    python -m vibe_search.train heads      # stage 1: new projections only
    python -m vibe_search.train finetune   # stage 2: also the encoders' last layers

Why two stages? At the start the projections are random, so the gradients they
send back are noise. Letting that noise into the pretrained encoders would
damage what they already know. So first we train only the projections, with the
encoders frozen, and then unfreeze a few layers with a much smaller learning rate.

Stage 1 has a useful side effect: a frozen encoder always gives the same output
for the same input, so we run the encoders ONCE, store their features, and train
on those. An epoch then takes seconds, cheap enough to try many settings.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from vibe_search.embed import pick_device
from vibe_search.mel import eval_windows, normalise, random_start, take_window
from vibe_search.model import (MAX_LOGIT_SCALE, TEXT_ENCODER, MiniClap, contrastive_loss, load_model,
                               save_model, tokenise)
from vibe_search.prepare import DATA_DIR, ClipStore
from vibe_search.retrieval import retrieval_metrics

HEADS_DIR = Path("models/mini-clap-heads")
FINETUNED_DIR = Path("models/mini-clap")


def set_seed(seed: int) -> None:
    """Same seed, same run (nearly, on a GPU). Without this you can't tell
    whether a better score came from your change or from luck."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def mixed_precision(device: str):
    """Run the heavy maths in 16-bit floats on NVIDIA GPUs: about half the
    memory and noticeably faster. Elsewhere, do nothing."""
    return torch.autocast("cuda", dtype=torch.float16) if device == "cuda" else nullcontext()


def warmup_cosine(step: int, total: int, warmup: int) -> float:
    """Learning-rate multiplier: ramp up from 0, then decay along a cosine.
    The ramp avoids huge first steps while Adam's statistics are still poor."""
    if step < warmup:
        return (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    return 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


# ---------------------------------------------------------------- features

@torch.no_grad()
def extract_features(model: MiniClap, store: ClipStore, tokenizer, device: str, batch_size: int = 32) -> dict:
    """Run both frozen encoders once over a split.

    Returns `audio` (one row per 10 s window) and `text` (one row per caption),
    plus `audio_owner` / `text_owner`: which clip each row belongs to.
    """
    model.eval()
    audio, audio_owner, text, text_owner = [], [], [], []
    start = time.time()

    def flush(windows):
        with mixed_precision(device):
            audio.append(model.audio_features(torch.cat(windows).to(device)).float().cpu())

    pending, count = [], 0
    for i in range(len(store)):
        windows = normalise(eval_windows(store.mel(i)))
        pending.append(windows)
        count += len(windows)
        audio_owner += [i] * len(windows)
        if count >= batch_size:
            flush(pending)
            pending, count = [], 0
        if (i + 1) % 2000 == 0:
            print(f"  features: {i + 1}/{len(store)} clips, {time.time() - start:.0f}s", flush=True)
    if pending:
        flush(pending)

    captions = [(i, c) for i in range(len(store)) for c in store.captions(i)]
    text_owner = [i for i, _ in captions]
    for j in range(0, len(captions), 256):
        tokens = tokenise(tokenizer, [c for _, c in captions[j:j + 256]], device)
        with mixed_precision(device):
            text.append(model.text_features(**tokens).float().cpu())
    return {"audio": torch.cat(audio), "audio_owner": torch.tensor(audio_owner),
            "text": torch.cat(text), "text_owner": torch.tensor(text_owner), "clips": len(store)}


def cached_features(split: str, model: MiniClap, tokenizer, data_dir: Path, device: str) -> dict:
    path = data_dir / f"{split}_features.pt"
    if path.exists():
        return torch.load(path, weights_only=True)
    print(f"Extracting {split} features (once; later runs reuse {path})")
    features = extract_features(model, ClipStore(split, data_dir), tokenizer, device)
    torch.save(features, path)
    return features


def rows_by_clip(owner: torch.Tensor, clips: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Where each clip's rows start and how many it has (rows are in clip order)."""
    counts = torch.bincount(owner, minlength=clips)
    return counts.cumsum(0) - counts, counts


@torch.no_grad()
def evaluate(model: MiniClap, features: dict, device: str) -> dict[str, float]:
    """Text-to-audio retrieval on held-out clips, one (the first) caption each."""
    model.eval()
    windows = model.audio_proj(features["audio"].to(device))
    clip_vecs = torch.zeros(features["clips"], windows.shape[1], device=device)
    clip_vecs.index_add_(0, features["audio_owner"].to(device), windows)  # sum of each clip's windows
    clip_vecs = F.normalize(clip_vecs, dim=-1)

    first, _ = rows_by_clip(features["text_owner"], features["clips"])
    text_vecs = model.text_proj(features["text"][first].to(device))
    metrics = retrieval_metrics(text_vecs.cpu().numpy(), clip_vecs.cpu().numpy(), np.arange(len(first)))

    # The loss depends on batch size, so use a fixed one to compare like with like.
    size = min(256, len(first))
    losses = [contrastive_loss(clip_vecs[i:i + size], text_vecs[i:i + size], model.logit_scale).item()
              for i in range(0, len(first) - size + 1, size)]
    return {"val_loss": sum(losses) / len(losses), **metrics}


# ---------------------------------------------------------------- shared loop

def fit(model: MiniClap, batches, steps_per_epoch: int, validate, groups: list[dict], args, out: Path) -> dict:
    """The training loop, shared by both stages.

    `batches()` yields (audio embeddings, text embeddings) for one epoch, and
    `validate()` returns the validation metrics.
    """
    optimiser = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    total = steps_per_epoch * args.epochs
    schedule = torch.optim.lr_scheduler.LambdaLR(
        optimiser, lambda s: warmup_cosine(s, total, warmup=max(1, total // 10)))
    # 16-bit gradients can underflow to zero; the scaler multiplies the loss up
    # before backward() and divides the gradients back down before the step.
    scaler = torch.amp.GradScaler("cuda", enabled=args.device == "cuda")
    params = [p for g in groups for p in g["params"]]

    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    # The starting point counts as epoch 0. If training only makes things worse
    # (fine-tuning can), we keep what we started with.
    best, history = {"epoch": 0, **validate()}, []
    save_model(model, out, {"settings": settings, "validation": best})
    print(f"before training: val R@10 {best['R@10']:.3f}")
    for epoch in range(1, args.epochs + 1):
        model.train()
        start, losses = time.time(), []
        for audio, text in batches():
            loss = contrastive_loss(audio.float(), text.float(), model.logit_scale)
            optimiser.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimiser)
            # One freak batch shouldn't be able to throw the weights far away.
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            scaler.step(optimiser)
            scaler.update()
            schedule.step()
            with torch.no_grad():
                model.logit_scale.clamp_(max=MAX_LOGIT_SCALE)
            losses.append(loss.item())

        row = {"epoch": epoch, "train_loss": sum(losses) / len(losses), **validate(),
               "temperature": math.exp(-model.logit_scale.item()), "seconds": time.time() - start}
        history.append(row)
        # Keep the best epoch, not the last one: once the model overfits, later
        # epochs improve the training loss while validation gets worse.
        improved = row["R@10"] > best["R@10"]
        if improved:
            best = row
            save_model(model, out, {"settings": settings, "validation": row})
        print(f"epoch {epoch:2d}  train loss {row['train_loss']:.3f}  val loss {row['val_loss']:.3f}  "
              f"val R@10 {row['R@10']:.3f}  {row['seconds']:.0f}s{'  <- best' if improved else ''}", flush=True)

    with open(out / "history.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    print(f"Best epoch {best['epoch']}: val R@10 {best['R@10']:.3f}, saved to {out}")
    return best


# ---------------------------------------------------------------- stage 1

def feature_batches(features: dict, batch_size: int, device: str):
    """One epoch of random (audio window, caption) feature pairs."""
    clips = features["clips"]
    pairs = []
    for kind in ("audio", "text"):
        first, count = rows_by_clip(features[f"{kind}_owner"], clips)
        pairs.append(first + (torch.rand(clips) * count).long())  # a random row of each clip
    order = torch.randperm(clips)
    # Drop the last, smaller batch: fewer negatives would make its loss lower.
    for i in range(0, clips - batch_size + 1, batch_size):
        chosen = order[i:i + batch_size]
        yield (features["audio"][pairs[0][chosen]].to(device),
               features["text"][pairs[1][chosen]].to(device))


def train_heads(args, encoders=None, tokenizer=None) -> dict:
    set_seed(args.seed)
    model = MiniClap(dropout=args.dropout, temperature=args.temperature, encoders=encoders).to(args.device)
    model.freeze_encoders()
    tokenizer = tokenizer or load_tokenizer()
    train = cached_features("train", model, tokenizer, args.data, args.device)
    valid = cached_features("valid", model, tokenizer, args.data, args.device)
    args.batch_size = min(args.batch_size, train["clips"])

    def batches():
        for audio, text in feature_batches(train, args.batch_size, args.device):
            yield model.audio_proj(audio), model.text_proj(text)

    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": args.lr}]
    return fit(model, batches, train["clips"] // args.batch_size,
               lambda: evaluate(model, valid, args.device), groups, args, args.out)


# ---------------------------------------------------------------- stage 2

class PairDataset(torch.utils.data.Dataset):
    """A random 10 s crop and a random caption of each clip, new every epoch."""

    def __init__(self, store: ClipStore):
        self.store = store

    def __len__(self) -> int:
        return len(self.store)

    def __getitem__(self, i: int):
        mel = self.store.mel(i)
        captions = self.store.captions(i)
        # torch's random numbers, not Python's: DataLoader gives every worker its
        # own torch seed.
        caption = captions[int(torch.randint(len(captions), (1,)))]
        return normalise(take_window(mel, random_start(len(mel)))), caption


def finetune(args, encoders=None, tokenizer=None) -> dict:
    set_seed(args.seed)
    model = load_model(args.start_from, encoders=encoders).to(args.device)
    model.freeze_encoders(unfreeze_last=args.unfreeze)
    tokenizer = tokenizer or load_tokenizer()
    dataset, valid_store = PairDataset(ClipStore("train", args.data)), ClipStore("valid", args.data)
    args.batch_size = min(args.batch_size, len(dataset))
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=args.workers,
        pin_memory=args.device == "cuda", collate_fn=lambda b: (torch.stack([m for m, _ in b]), [c for _, c in b]))

    def batches():
        for mels, captions in loader:
            tokens = tokenise(tokenizer, captions, args.device)
            with mixed_precision(args.device):
                audio = model.audio_proj(model.audio_features(mels.to(args.device, non_blocking=True)))
                text = model.text_proj(model.text_features(**tokens))
            yield audio, text

    def validate():  # the encoders are changing now, so features can't be cached
        return evaluate(model, extract_features(model, valid_store, tokenizer, args.device), args.device)

    is_encoder = lambda name: name.startswith(("audio_encoder", "text_encoder"))
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    groups = [{"params": [p for n, p in trainable if is_encoder(n)], "lr": args.encoder_lr},
              {"params": [p for n, p in trainable if not is_encoder(n)], "lr": args.lr}]
    return fit(model, batches, len(loader), validate, groups, args, args.out)


def load_tokenizer():
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(TEXT_ENCODER)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="vibe_search.train", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="stage", required=True)
    defaults = {"heads": dict(epochs=30, batch_size=512, lr=1e-3, out=HEADS_DIR),
                "finetune": dict(epochs=5, batch_size=64, lr=1e-4, out=FINETUNED_DIR)}
    for stage, d in defaults.items():
        p = sub.add_parser(stage, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
        p.add_argument("--epochs", type=int, default=d["epochs"])
        p.add_argument("--batch-size", type=int, default=d["batch_size"])
        p.add_argument("--lr", type=float, default=d["lr"], help="learning rate of the projections")
        p.add_argument("--weight-decay", type=float, default=0.01)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--data", type=Path, default=DATA_DIR)
        p.add_argument("--out", type=Path, default=d["out"])
        p.add_argument("--device", default=pick_device())
        if stage == "heads":
            p.add_argument("--dropout", type=float, default=0.2)
            p.add_argument("--temperature", type=float, default=0.07, help="starting temperature")
        else:
            p.add_argument("--start-from", type=Path, default=HEADS_DIR)
            p.add_argument("--unfreeze", type=int, default=2, help="how many last layers of each encoder to train")
            p.add_argument("--encoder-lr", type=float, default=1e-5)
            p.add_argument("--workers", type=int, default=2)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    train_heads(args) if args.stage == "heads" else finetune(args)


if __name__ == "__main__":
    main()
