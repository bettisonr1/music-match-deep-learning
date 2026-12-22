"""The long steps must survive being stopped, and must not disturb the evaluation set."""

import numpy as np
import pytest
import requests

from vibe_search import audio, embed, search
from vibe_search.library import Track, read_library, write_library


def tracks(n):
    return [Track(f"t{i}", f"Song {i}", "Band") for i in range(n)]


class Response:
    def __init__(self, payload=None, status_code=200):
        self.payload, self.status_code = payload, status_code

    def json(self):
        return self.payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(str(self.status_code))


class FakeSession:
    def __init__(self, *responses):
        self.responses = list(responses)

    def get(self, url, **kwargs):
        return self.responses.pop(0)


@pytest.fixture
def no_sleep(monkeypatch):
    waits = []
    monkeypatch.setattr(audio.time, "sleep", waits.append)
    return waits


@pytest.mark.parametrize("busy", [Response(status_code=403), Response(status_code=429),
                                  Response({"error": {"code": 4, "message": "Quota"}})])
def test_waits_when_throttled(no_sleep, busy):
    ok = Response({"data": []})
    assert audio.get_json(FakeSession(busy, ok), "u", {}) == {"data": []}
    assert no_sleep == [audio.THROTTLE_WAITS_S[0]]


def test_lasting_throttle_and_api_errors_are_errors_not_empty_results(no_sleep):
    quota = {"error": {"code": 4}}
    with pytest.raises(requests.RequestException):
        audio.get_json(FakeSession(*[Response(quota)] * 3), "u", {})
    with pytest.raises(requests.RequestException):
        audio.get_json(FakeSession(Response({"error": {"code": 800}})), "u", {})


@pytest.fixture
def matcher(tmp_path, monkeypatch):
    """Runs audio.main with a fake match_track; `run.seen` lists the tracks searched."""
    write_library(tracks(30), tmp_path / "library.csv")
    write_library(tracks(3), tmp_path / "subset.csv")

    def run(name, behaviour=lambda t: "matched", *extra):
        run.seen = []

        def fake(session, track, audio_dir, country):
            status = behaviour(track)
            run.seen.append(track.track_id)
            row = {c: "" for c in audio.MATCH_COLUMNS}
            row.update(track_id=track.track_id, title=track.title, artist=track.artist, status=status)
            if status == "matched":
                clip = tmp_path / f"{track.track_id}.mp3"
                clip.write_bytes(b"x")
                row.update(source="deezer", score="1.0", audio_path=str(clip))
            return row

        monkeypatch.setattr(audio, "match_track", fake)
        audio.main(["--tracks", str(tmp_path / name), "--matches", str(tmp_path / "m.csv"), *extra])
        return audio.load_previous(tmp_path / "m.csv")

    return run


def test_interrupted_run_carries_on(matcher):
    def stop_at_10(t):
        if t.track_id == "t10":
            raise KeyboardInterrupt
        return "matched"

    assert len(matcher("library.csv", stop_at_10)) == 10
    assert len(matcher("library.csv")) == 30
    assert matcher.seen == [f"t{i}" for i in range(10, 30)]


def test_subset_run_keeps_library_rows(matcher):
    matcher("library.csv")
    assert len(matcher("subset.csv")) == 30
    assert matcher.seen == []


def test_stops_when_offline_then_retries_errors_last(matcher):
    assert len(matcher("library.csv", lambda t: "error")) == audio.MAX_FAILURES_IN_A_ROW
    matcher("library.csv")
    assert matcher.seen == [f"t{i}" for i in [*range(10, 30), *range(10)]]


def test_unmatched_is_only_searched_again_with_retry(matcher):
    matcher("library.csv", lambda t: "unmatched" if t.track_id == "t5" else "matched")
    matcher("library.csv")
    assert matcher.seen == []
    assert matcher("library.csv", lambda t: "matched", "--retry")["t5"]["status"] == "matched"


@pytest.fixture
def embedder(tmp_path, monkeypatch):
    """Runs embed.main with a fake CLAP. Vectors depend on the clip and on the call,
    so a vector that was recomputed is recognisably different."""
    calls = []

    class FakeClap:
        device = "cpu"
        sample_rate = embed.SAMPLE_RATE

        def __init__(self, *args):
            pass

        def embed_audio(self, wave):
            calls.append(int(wave[0]))
            return embed._l2_normalize(np.random.default_rng([int(wave[0]), len(calls)]).normal(size=8))

        def embed_text(self, texts):
            return embed._l2_normalize(np.ones((1, 8)))

    def load(path, sr):
        if fail_at and path.stem == fail_at[0]:
            raise KeyboardInterrupt
        return np.zeros(0) if path.stem in empty else np.array([float(path.stem[1:])])

    fail_at, empty = [], []
    monkeypatch.setattr(embed, "load_embedder", FakeClap)
    monkeypatch.setattr(search, "load_embedder", FakeClap)
    monkeypatch.setattr(embed, "load_audio", load)

    def run(n, *extra, model="clap"):
        rows = []
        for t in tracks(n):
            clip = tmp_path / f"{t.track_id}.mp3"
            clip.touch()
            rows.append({"track_id": t.track_id, "status": "matched", "audio_path": str(clip)})
        audio.write_matches(rows, tmp_path / "m.csv")
        calls.clear()
        out = tmp_path / "clap.npz"
        embed.main(["--matches", str(tmp_path / "m.csv"), "--out", str(out), "--model", model, *extra])
        return search.Index.load(out)

    run.calls, run.fail_at, run.empty = calls, fail_at, empty
    return run


def test_only_new_clips_are_embedded(embedder):
    small = embedder(5)
    grown = embedder(12)
    assert embedder.calls == list(range(5, 12))
    assert grown.track_ids == [f"t{i}" for i in range(12)]
    np.testing.assert_array_equal(grown.vectors[:5], small.vectors)
    embedder(12, "--rebuild")
    assert len(embedder.calls) == 12


def test_index_made_by_an_older_version_is_reused(embedder, tmp_path):
    vectors = np.eye(3, 8, dtype=np.float32)
    np.savez(tmp_path / "clap.npz", track_ids=np.array(["t0", "t1", "t2"]), vectors=vectors,
             model_name=np.array("clap"))  # no `weights` entry
    np.testing.assert_array_equal(embedder(4).vectors[:3], vectors)
    assert embedder.calls == [3]


def test_interrupted_embedding_is_saved_and_empty_files_are_skipped(embedder):
    embedder.empty.append("t1")
    embedder.fail_at.append("t4")
    assert embedder(6).track_ids == ["t0", "t2", "t3"]
    embedder.fail_at.clear()
    assert embedder(6).track_ids == ["t0", "t2", "t3", "t4", "t5"]


def test_another_model_or_retrained_weights_start_again(embedder, tmp_path):
    embedder(3)
    folder = tmp_path / "mini-clap"
    folder.mkdir()
    (folder / "mini_clap.pt").write_bytes(b"first training")
    embedder(3, model=str(folder))
    assert len(embedder.calls) == 3
    embedder(3, model=str(folder))
    assert embedder.calls == []
    (folder / "mini_clap.pt").write_bytes(b"second training")
    embedder(3, model=str(folder))
    assert len(embedder.calls) == 3


def test_growing_the_index_does_not_change_evaluation(embedder, tmp_path):
    write_library(tracks(5), tmp_path / "subset.csv")
    write_library(tracks(40), tmp_path / "library.csv")
    index = tmp_path / "clap.npz"
    embedder(5)
    before = search.Searcher(index, tmp_path / "subset.csv").search("q", 5)
    embedder(40)
    assert search.Searcher(index, tmp_path / "subset.csv").search("q", 5) == before
    everything = search.Searcher(index, tmp_path / "library.csv").search("q", 40)
    assert {h.track_id for h in everything} == {t.track_id for t in read_library(tmp_path / "library.csv")}
