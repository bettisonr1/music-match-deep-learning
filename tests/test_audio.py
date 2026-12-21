from vibe_search.audio import Candidate, best_match, normalize, parse_deezer, parse_itunes
from vibe_search.library import Track


def test_normalize_strips_version_noise():
    assert normalize("Karma Police - Remastered 2011") == "karma police"
    assert normalize("Get Lucky (feat. Pharrell Williams) [Radio Edit]") == "get lucky"
    assert normalize("Sigur Rós") == "sigur ros"
    assert normalize("Simon & Garfunkel") == "simon and garfunkel"
    assert normalize("Re-Rewind") == "re rewind"


TRACK = Track("t1", "Karma Police - Remastered", "Radiohead", duration_ms=264000)


def test_best_match_prefers_closest_duration():
    studio = Candidate("itunes", "Karma Police", "Radiohead", 263000, "u1")
    live = Candidate("itunes", "Karma Police (Live)", "Radiohead", 320000, "u2")
    cand, score, diff = best_match(TRACK, [live, studio])
    assert cand is studio
    assert diff == 1.0


def test_best_match_rejects_wrong_artist_or_title():
    cover = Candidate("deezer", "Karma Police", "Some Cover Band", 264000, "u")
    other = Candidate("deezer", "Paranoid Android", "Radiohead", 264000, "u")
    assert best_match(TRACK, [cover, other]) is None


def test_parse_itunes_keeps_songs_with_previews():
    payload = {"results": [
        {"kind": "song", "trackName": "A", "artistName": "B", "trackTimeMillis": 1000, "previewUrl": "p"},
        {"kind": "song", "trackName": "No preview", "artistName": "B"},
        {"kind": "music-video", "trackName": "V", "artistName": "B", "previewUrl": "p"},
    ]}
    assert parse_itunes(payload) == [Candidate("itunes", "A", "B", 1000, "p")]


def test_parse_deezer_converts_seconds():
    payload = {"data": [
        {"title": "A", "artist": {"name": "B"}, "duration": 200, "preview": "p"},
        {"title": "C", "artist": {"name": "B"}, "duration": 100, "preview": ""},
    ]}
    assert parse_deezer(payload) == [Candidate("deezer", "A", "B", 200000, "p")]
