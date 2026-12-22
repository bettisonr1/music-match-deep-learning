from vibe_search.evaluate import find_clip, pending_rows, precision_at_k


def row(q, tid, rel=""):
    return {"query": q, "track_id": tid, "artist": "a", "title": tid, "relevant": rel}


def test_pending_rows_skips_labelled():
    j = {("q", "1"): row("q", "1", "1"), ("q", "2"): row("q", "2", "0"), ("q", "3"): row("q", "3")}
    assert [r["track_id"] for r in pending_rows(j)] == ["3"]


def test_find_clip_any_extension(tmp_path):
    (tmp_path / "abc.m4a").write_bytes(b"")
    assert find_clip("abc", tmp_path).name == "abc.m4a"
    assert find_clip("missing", tmp_path) is None


def test_precision_counts_unjudged_as_not_relevant():
    p, unjudged = precision_at_k(["a", "b"], {"a": "1"}, k=2)
    assert (p, unjudged) == (0.5, 1)
