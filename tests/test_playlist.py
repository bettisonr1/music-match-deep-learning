from vibe_search.app import find_indexes, next_playable, track_label
from vibe_search.library import Track
from vibe_search.playlist import (
    PlaylistItem,
    build_playlist,
    list_playlists,
    load_playlist,
    save_playlist,
)
from vibe_search.search import Hit

TRACKS = {t.track_id: t for t in [
    Track("a1", "One", "Artist A"),
    Track("a1b", "One - Remastered 2011", "Artist A"),
    Track("a2", "Two", "Artist A"),
    Track("a3", "Three", "Artist A"),
    Track("b1", "One", "Artist B"),
    Track("j1", "東京", "Artist J"),
    Track("j2", "大阪", "Artist J"),
]}


def hits(*ids):
    return [Hit(t, 1 - i / 10) for i, t in enumerate(ids)]


def ids(items):
    return [i.track.track_id for i in items]


def test_keeps_rank_order_and_length():
    assert ids(build_playlist(hits("a2", "b1", "a1"), TRACKS, 2)) == ["a2", "b1"]


def test_skips_same_song_twice_but_not_same_title_by_another_artist():
    assert ids(build_playlist(hits("a1", "a1b", "b1"), TRACKS, 5)) == ["a1", "b1"]


def test_non_latin_titles_are_not_treated_as_duplicates():
    assert ids(build_playlist(hits("j1", "j2"), TRACKS, 5)) == ["j1", "j2"]


def test_artist_cap_pulls_in_lower_ranked_tracks():
    assert ids(build_playlist(hits("a1", "a2", "a3", "b1"), TRACKS, 3, 2)) == ["a1", "a2", "b1"]


def test_ignores_hits_missing_from_track_list():
    assert ids(build_playlist(hits("gone", "a1"), TRACKS, 5)) == ["a1"]


def test_save_and_load_round_trip_without_overwriting(tmp_path):
    items = build_playlist(hits("j1", "a1"), TRACKS, 5, mood='slow, "warm"')
    first = save_playlist(items, "../rainy/day", tmp_path)
    second = save_playlist(items, "../rainy/day", tmp_path)
    assert first.parent == second.parent == tmp_path
    assert first != second
    loaded = load_playlist(first)
    assert ids(loaded) == ["j1", "a1"]
    assert loaded[0].mood == 'slow, "warm"'
    assert set(list_playlists(tmp_path)) == {"rainy day", "rainy day (2)"}


def test_next_playable_skips_tracks_without_a_clip(tmp_path):
    clip = tmp_path / "b1.mp3"
    clip.touch()
    items = build_playlist(hits("a1", "a2", "b1"), TRACKS, 5)
    clips = {"b1": clip, "a2": tmp_path / "missing.mp3"}
    assert next_playable(items, clips, after="a1").track.track_id == "b1"
    assert next_playable(items, clips, after="b1") is None


def test_track_label_escapes_html():
    label = track_label(1, PlaylistItem(Track("x", "<script>", "A & B"), 0.5))
    assert "<script>" not in label
    assert "A &amp; B" in label


def test_find_indexes_lists_default_first(tmp_path):
    for name in ("aaa", "clap"):
        (tmp_path / f"{name}.npz").touch()
    assert list(find_indexes(tmp_path / "clap.npz")) == ["clap", "aaa"]
