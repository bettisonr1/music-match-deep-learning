import json
import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from transformers import ASTConfig, ASTFeatureExtractor, ASTModel, DistilBertConfig, DistilBertModel

from vibe_search import evaluate as ev
from vibe_search import mel as M
from vibe_search import train as T
from vibe_search.model import MiniClap, contrastive_loss, load_model, save_model
from vibe_search.prepare import captions_for
from vibe_search.retrieval import retrieval_metrics


def tiny_encoders():
    """Same architectures as the real encoders, small enough to train in a test."""
    torch.manual_seed(0)
    audio = ASTModel(ASTConfig(hidden_size=16, num_hidden_layers=3, num_attention_heads=2, intermediate_size=32,
                               frequency_stride=64, time_stride=64))
    text = DistilBertModel(DistilBertConfig(vocab_size=50, dim=16, n_layers=3, n_heads=2, hidden_dim=32))
    return audio, text


class ToyTokenizer:
    def __call__(self, texts, **_):
        ids = [[1 + ord(c) % 49 for c in t[:8]] for t in texts]
        width = max(map(len, ids))
        return {"input_ids": torch.tensor([i + [0] * (width - len(i)) for i in ids]),
                "attention_mask": torch.tensor([[1] * len(i) + [0] * (width - len(i)) for i in ids])}


def write_split(folder, split, clips=16):
    items, offset = [], 0
    with open(folder / f"{split}.mel", "wb") as f:
        for i in range(clips):
            frames = 1100 + 100 * (i % 3)
            f.write(np.random.randn(frames, M.N_MELS).astype(np.float16).tobytes())
            items.append({"key": str(i), "offset": offset, "frames": frames,
                          "captions": [f"clip {i}", chr(97 + i) * 5][: 1 + i % 2]})
            offset += frames
    (folder / f"{split}.json").write_text(json.dumps(items))


def test_log_mel_matches_the_extractor_ast_was_trained_with():
    wave = np.random.default_rng(0).normal(0, 0.1, M.SAMPLE_RATE * 5).astype(np.float32)
    theirs = ASTFeatureExtractor()(wave, sampling_rate=M.SAMPLE_RATE, return_tensors="pt").input_values[0]
    ours = M.normalise(M.take_window(M.LogMel()(torch.tensor(wave)[None])[0]))
    assert torch.allclose(ours, theirs, atol=1e-3)


def test_eval_windows_cover_clip_and_drop_scrap():
    assert M.eval_windows(torch.zeros(2926, 128)).shape == (3, 1024, 128)
    assert M.eval_windows(torch.zeros(1100, 128)).shape == (1, 1024, 128)
    assert M.eval_windows(torch.zeros(50, 128)).shape == (1, 1024, 128)


def test_loss_is_low_for_matched_pairs_and_ln_b_for_guessing():
    vecs, scale = torch.eye(8), torch.tensor(math.log(20.0))
    assert contrastive_loss(vecs, vecs, scale) < 0.01
    assert contrastive_loss(vecs, vecs.roll(1, 0), scale) > 5
    same = torch.ones(8, 4) / 2
    assert contrastive_loss(same, same, scale).item() == pytest.approx(math.log(8), abs=1e-4)


def test_recall_and_ties():
    audio = np.eye(20)
    assert retrieval_metrics(audio, audio, np.arange(20))["R@1"] == 1.0
    collapsed = np.ones((20, 4))
    assert retrieval_metrics(collapsed, collapsed, np.arange(20))["R@10"] == 0.0


def test_freezing_then_unfreezing_last_layers():
    model = MiniClap(encoders=tiny_encoders())
    model.freeze_encoders()
    names = {n.split(".")[0] for n, p in model.named_parameters() if p.requires_grad}
    assert names == {"audio_proj", "text_proj", "logit_scale"}
    model.freeze_encoders(unfreeze_last=1)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad and "text_encoder" in n]
    assert trainable and all(".2." in n for n in trainable)


def test_both_stages_train_save_and_reload(tmp_path):
    for split in ("train", "valid"):
        write_split(tmp_path, split)
    common = ["--data", str(tmp_path), "--device", "cpu", "--batch-size", "8"]
    heads = T.parse_args(["heads", "--epochs", "3", "--out", str(tmp_path / "h"), *common])
    T.train_heads(heads, tiny_encoders(), ToyTokenizer())
    assert (tmp_path / "h/history.csv").read_text().count("\n") == 4

    tune = T.parse_args(["finetune", "--epochs", "1", "--unfreeze", "1", "--workers", "0",
                         "--start-from", str(tmp_path / "h"), "--out", str(tmp_path / "f"), *common])
    best = T.finetune(tune, tiny_encoders(), ToyTokenizer())

    # The reloaded model must score exactly what was reported when it was saved.
    model = load_model(tmp_path / "f", tiny_encoders())
    features = T.extract_features(model, T.ClipStore("valid", tmp_path), ToyTokenizer(), "cpu")
    assert T.evaluate(model, features, "cpu")["val_loss"] == pytest.approx(best["val_loss"], abs=1e-5)


def test_training_that_only_hurts_keeps_the_starting_model(tmp_path):
    model = MiniClap(encoders=tiny_encoders())
    model.freeze_encoders()
    start = model.audio_proj.net[1].weight.detach().clone()
    args = T.parse_args(["heads", "--epochs", "2", "--device", "cpu"])
    scores = iter([0.5, 0.4, 0.3])

    def batches():
        yield model.audio_proj(torch.randn(4, 16)), model.text_proj(torch.randn(4, 16))

    groups = [{"params": [p for p in model.parameters() if p.requires_grad], "lr": 0.1}]
    best = T.fit(model, batches, 1, lambda: {"val_loss": 1.0, "R@10": next(scores)}, groups, args, tmp_path)
    assert best["epoch"] == 0
    assert torch.equal(load_model(tmp_path, tiny_encoders()).audio_proj.net[1].weight, start)


def test_save_skips_frozen_weights(tmp_path):
    model = MiniClap(encoders=tiny_encoders())
    model.freeze_encoders()
    save_model(model, tmp_path, {})
    assert not any("encoder" in k for k in torch.load(tmp_path / "mini_clap.pt", weights_only=True))


def test_captions_include_tags_and_skip_blanks():
    row = {"caption_writing": "A slow song.", "caption_summary": "", "caption_paraphrase": None,
           "tag_top188": ["jazz", "piano"]}
    assert captions_for(row) == ["A slow song.", "jazz, piano"]


def test_compare_uses_only_queries_judged_for_both(tmp_path, capsys):
    for name, ids in (("a", "xy"), ("b", "xz")):
        rows = [f"{q},{r},{t},0.5" for q in ("q1", "q2") for r, t in enumerate(ids, 1)]
        (tmp_path / f"{name}.csv").write_text("query,rank,track_id,score\n" + "\n".join(rows) + "\n")
    judged = [("q1", "x", "1"), ("q1", "y", "1"), ("q1", "z", "0"), ("q2", "x", "1"), ("q2", "y", "1"), ("q2", "z", "")]
    ev.write_judgments([{"query": q, "track_id": t, "artist": "", "title": "", "relevant": r}
                        for q, t, r in judged], tmp_path / "j.csv")
    ev.main(["compare", "a", "b", "--runs-dir", str(tmp_path), "--judgments", str(tmp_path / "j.csv"),
             "--min-fits", "3"])
    out = capsys.readouterr().out
    assert "0.200         0.100  MEAN over 1 queries judged" in out
    assert "MEAN over 0 of those" in out  # q1 has only 2 known fits
