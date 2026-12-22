import pytest

from vibe_search import ingest
from vibe_search.ingest import fetch_saved_tracks, merge_previous, track_from_spotify
from vibe_search.library import Track, make_track_id, read_library, sample_subset, write_library


def test_hand_written_csv_gets_ids_and_skips_blanks(tmp_path):
    path = tmp_path / "mine.csv"
    path.write_text("title,artist\nKarma Police,Radiohead\n,\nSo What,Miles Davis\n")
    tracks = read_library(path)
    assert [t.title for t in tracks] == ["Karma Police", "So What"]
    assert tracks[0].track_id == make_track_id("Karma Police", "Radiohead")
    assert tracks[0].track_id.startswith("local-")


def test_round_trip(tmp_path):
    tracks = [Track("abc", "Title", "Artist", "Album", 123000, "jazz|bebop", "https://x")]
    path = tmp_path / "lib.csv"
    write_library(tracks, path)
    assert read_library(path) == tracks


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("name,band\nA,B\n")
    try:
        read_library(path)
    except ValueError as e:
        assert "artist" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_subset_is_reproducible():
    tracks = [Track(str(i), f"t{i}", "a") for i in range(50)]
    a = sample_subset(tracks, 10, seed=1)
    assert a == sample_subset(tracks, 10, seed=1)
    assert len(a) == 10
    assert sample_subset(tracks, 100) == tracks


def _item(tid, name="Song", artist="Band"):
    return {"track": {"id": tid, "name": name, "duration_ms": 200000,
                      "artists": [{"id": "art-" + artist, "name": artist}],
                      "album": {"name": "LP"},
                      "external_urls": {"spotify": f"https://open.spotify.com/track/{tid}"}}}


def test_track_from_spotify():
    t = track_from_spotify(_item("id1"))
    assert (t.track_id, t.title, t.artist, t.album, t.duration_ms) == ("id1", "Song", "Band", "LP", 200000)


class FakeSpotify:
    """Two pages of Liked Songs, including a local file with no id."""

    def __init__(self):
        self.pages = [
            {"items": [_item("a"), {"track": {"id": None, "name": "local"}}], "next": "p2"},
            {"items": [_item("b", artist="Other")], "next": None},
        ]

    def current_user_saved_tracks(self, limit):
        return self.pages[0]

    def next(self, page):
        return self.pages[1]


def test_fetch_saved_tracks_pages_and_skips_local_files():
    tracks, artist_ids, complete = fetch_saved_tracks(FakeSpotify())
    assert complete
    assert [t.track_id for t in tracks] == ["a", "b"]
    assert artist_ids == {"a": "art-Band", "b": "art-Other"}


def test_partial_import_keeps_older_tracks_and_known_genres():
    old = [Track("a", "A", "x", genres="jazz"), Track("b", "B", "y")]
    new = [Track("c", "C", "z"), Track("a", "A", "x")]
    partial = merge_previous(new, old, complete=False)
    assert [t.track_id for t in partial] == ["c", "a", "b"]
    assert partial[1].genres == "jazz"
    assert [t.track_id for t in merge_previous(new, old, complete=True)] == ["c", "a"]


def test_subset_is_not_replaced_by_accident(tmp_path):
    library, out = tmp_path / "library.csv", tmp_path / "subset.csv"
    write_library([Track(str(i), f"t{i}", "a") for i in range(20)], library)
    args = ["subset", "--n", "5", "--library", str(library), "--out", str(out)]
    ingest.main(args)
    before = out.read_text()
    with pytest.raises(SystemExit):
        ingest.main([*args, "--seed", "1"])
    assert out.read_text() == before
    ingest.main([*args, "--seed", "1", "--force"])
    assert out.read_text() != before
