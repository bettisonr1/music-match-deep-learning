import shutil
import subprocess

import numpy as np
import pytest

from vibe_search.embed import _l2_normalize, check_spread, chunk_waveform, load_audio, save_index
from vibe_search.evaluate import precision_at_k, read_queries
from vibe_search.search import Index

SR = 48_000


def test_chunking_drops_short_tail():
    wave = np.zeros(int(SR * 30.5), dtype=np.float32)
    chunks = chunk_waveform(wave)
    assert [len(c) for c in chunks] == [SR * 10] * 3


def test_chunking_keeps_tail_over_minimum_and_short_clips():
    assert len(chunk_waveform(np.zeros(SR * 25, dtype=np.float32))) == 3
    assert len(chunk_waveform(np.zeros(SR * 2, dtype=np.float32))) == 1


def test_index_ranks_by_cosine_and_round_trips(tmp_path):
    vectors = _l2_normalize(np.array([[1, 0, 0], [0.7, 0.7, 0], [0, 0, 1]], dtype=np.float32))
    path = tmp_path / "idx.npz"
    save_index(path, ["a", "b", "c"], vectors, "some/model")
    index = Index.load(path)
    assert index.model_name == "some/model"
    hits = index.search(np.array([1, 0, 0], dtype=np.float32), k=2)
    assert [h.track_id for h in hits] == ["a", "b"]
    assert hits[0].score == pytest.approx(1.0)


def test_precision_counts_unjudged_as_not_relevant():
    labels = {"a": "1", "b": "0", "c": "1"}
    p, unjudged = precision_at_k(["a", "b", "c", "d"], labels, k=4)
    assert p == 0.5
    assert unjudged == 1


def test_precision_divides_by_k_even_with_fewer_results():
    p, _ = precision_at_k(["a"], {"a": "1"}, k=10)
    assert p == 0.1


def test_read_queries_skips_comments(tmp_path):
    path = tmp_path / "q.txt"
    path.write_text("# header\n\nsad piano\n  # indented comment\nfast punk\n")
    assert read_queries(path) == ["sad piano", "fast punk"]


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_load_audio_resamples_to_mono_48k(tmp_path):
    path = tmp_path / "tone.mp3"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                    "-ac", "2", "-ar", "44100", str(path)], check=True)
    wave = load_audio(path)
    assert wave.dtype == np.float32
    assert abs(len(wave) - 2 * SR) < SR * 0.1  # mp3 adds a little padding


def test_check_spread_flags_collapsed_embeddings(capsys):
    collapsed = _l2_normalize(np.ones((4, 8), dtype=np.float32) + 1e-3 * np.eye(4, 8))
    assert check_spread(collapsed) > 0.98
    assert "WARNING" in capsys.readouterr().out
    assert check_spread(np.eye(3, dtype=np.float32)) == pytest.approx(0.0)
