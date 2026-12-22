"""Phase 4: a small web app that makes a playlist from a mood or description.

Runs on your own machine and opens in the browser. It uses the clips and
embeddings from steps 1 and 2, so run those first.

Usage:
    python -m vibe_search.app

Every index in `data/embeddings/` shows up in the app's "Model" menu, so a
second model appears next to CLAP once its clip vectors are saved there.
"""

from __future__ import annotations

import argparse
from functools import lru_cache
from html import escape
from pathlib import Path

import gradio as gr

from vibe_search.audio import MATCHES_CSV
from vibe_search.embed import DEFAULT_INDEX, matched_clips
from vibe_search.library import DEFAULT_LIBRARY
from vibe_search.playlist import (
    PLAYLIST_DIR,
    PlaylistItem,
    build_playlist,
    list_playlists,
    load_playlist,
    save_playlist,
)
from vibe_search.search import Searcher

EXAMPLES = [
    "rainy day jazz, slow and warm",
    "upbeat dance tracks for a party",
    "chilled lo-fi beats to study to",
    "late night drive through the city",
    "sad acoustic songs with soft vocals",
]

CSS = """
.gradio-container { max-width: 860px !important; margin: 0 auto !important; }
.track { align-items: center; padding: 6px 8px;
         border-bottom: 1px solid var(--border-color-primary); }
.track.playing { background: var(--color-accent-soft); }
.track > .block { flex: 1 1 0 !important; min-width: 0 !important; }
.track > button { flex: 0 0 84px !important; }
"""


def track_label(position: int, item: PlaylistItem) -> str:
    """One playlist row as HTML. Titles are escaped: they are data, not markup."""
    t = item.track
    label = f"<b>{position}. {escape(t.title)}</b><br>{escape(t.artist)}"
    if t.spotify_url.startswith("https://"):
        label += (f' · <a href="{escape(t.spotify_url)}" target="_blank" rel="noopener">'
                  "Open in Spotify</a>")
    return label


def next_playable(items: list[PlaylistItem], clips: dict[str, Path],
                  after: str | None = None) -> PlaylistItem | None:
    """The first track with a clip on disk, starting after track id `after`."""
    ids = [i.track.track_id for i in items]
    start = ids.index(after) + 1 if after in ids else 0
    return next((i for i in items[start:]
                 if i.track.track_id in clips and clips[i.track.track_id].exists()), None)


def build_app(indexes: dict[str, Path], clips: dict[str, Path], get_searcher,
              playlist_dir: Path = PLAYLIST_DIR) -> gr.Blocks:
    """`get_searcher(path)` returns a Searcher; passed in so tests can fake it."""

    def player(item: PlaylistItem | None):
        """Updates for (audio player, id of the track now playing)."""
        if item is None:
            return gr.Audio(value=None, label="Preview"), None
        t = item.track
        return gr.Audio(value=str(clips[t.track_id]), label=f"{t.title} by {t.artist}"), t.track_id

    def create(mood, length, max_per_artist, model):
        mood = (mood or "").strip()
        if not mood:
            raise gr.Error("Describe a mood first, for example: rainy day jazz.",
                           print_exception=False)
        searcher = get_searcher(indexes[model])
        hits = searcher.search(mood, len(searcher.index.track_ids))
        items = build_playlist(hits, searcher.tracks, int(length),
                               int(max_per_artist) or None, mood)
        if len(items) < length:
            gr.Info(f"Only {len(items)} tracks fit these settings.")
        return items, mood, *player(None)

    def play_all(items):
        first = next_playable(items, clips)
        if first is None:
            raise gr.Error("None of these tracks has a preview clip on disk.",
                           print_exception=False)
        return player(first)

    def save(items, name):
        path = save_playlist(items, name, playlist_dir)
        gr.Info(f"Saved to {path}")
        return (gr.Dropdown(choices=list_playlists(playlist_dir), value=path.stem),
                gr.DownloadButton(value=str(path), visible=True))

    def open_saved(name):
        if not name:
            raise gr.Error("Pick a saved playlist first.", print_exception=False)
        path = playlist_dir / f"{name}.csv"
        return (load_playlist(path), name, *player(None),
                gr.DownloadButton(value=str(path), visible=True))

    # Analytics off: this is a private, local app.
    with gr.Blocks(title="Vibe playlists", analytics_enabled=False) as app:
        playlist = gr.State([])
        now_playing = gr.State(None)

        gr.Markdown("# Vibe playlists\nDescribe a mood and get a playlist from your own library.")
        mood = gr.Textbox(label="Mood or description", placeholder=EXAMPLES[0], autofocus=True)
        gr.Examples(EXAMPLES, mood, label="Try one of these")
        with gr.Row():
            length = gr.Slider(5, 30, value=10, step=1, label="Number of tracks")
            max_per_artist = gr.Slider(0, 5, value=2, step=1, label="Most tracks per artist",
                                       info="0 means no limit")
        names = list(indexes)
        # Only worth showing once there is a choice to make.
        model = gr.Dropdown(names, value=names[0], label="Model", visible=len(names) > 1)
        create_btn = gr.Button("Create playlist", variant="primary")

        with gr.Column(visible=False) as result:
            with gr.Row():
                audio = gr.Audio(label="Preview", interactive=False, autoplay=True, scale=4,
                                 buttons=[])
                play_btn = gr.Button("▶ Play all", scale=1)

            # Created here, placed further down, so the track rows can refer to it.
            download = gr.DownloadButton("Download CSV", visible=False, scale=1, render=False)
            # The saved file no longer matches once the playlist changes.
            hide_download = dict(fn=lambda: gr.DownloadButton(visible=False), outputs=download)

            @gr.render(inputs=[playlist, now_playing], show_progress="hidden")
            def show_tracks(items, playing):
                if not items:
                    gr.Markdown("This playlist is empty.")
                for position, item in enumerate(items, 1):
                    tid = item.track.track_id
                    classes = ["track", "playing"] if tid == playing else ["track"]
                    with gr.Row(elem_classes=classes):
                        gr.HTML(track_label(position, item))
                        has_clip = next_playable([item], clips) is not None
                        play = gr.Button("▶ Play" if has_clip else "No clip", size="sm",
                                         interactive=has_clip, min_width=80)
                        remove = gr.Button("Remove", size="sm", min_width=80)
                    # item=item / tid=tid freeze this row's value for the callback;
                    # without it every button would act on the last row.
                    play.click(lambda item=item: player(item), None, [audio, now_playing],
                               show_progress="hidden")

                    def drop(items, playing, tid=tid):
                        left = [i for i in items if i.track.track_id != tid]
                        if tid == playing:
                            return left, *player(None)
                        return left, gr.skip(), playing

                    remove.click(drop, [playlist, now_playing], [playlist, audio, now_playing],
                                 show_progress="hidden").success(**hide_download)

            with gr.Row(equal_height=True):
                name = gr.Textbox(label="Playlist name", scale=3)
                save_btn = gr.Button("Save playlist", scale=1)
                download.render()

        with gr.Accordion("Saved playlists", open=False):
            with gr.Row(equal_height=True):
                saved = gr.Dropdown(list_playlists(playlist_dir), value=None,
                                    show_label=False, scale=3)
                open_btn = gr.Button("Open", scale=1)

        show = dict(fn=lambda: gr.Column(visible=True), outputs=result)
        gr.on([create_btn.click, mood.submit], create, [mood, length, max_per_artist, model],
              [playlist, name, audio, now_playing]).success(**show).success(**hide_download)
        play_btn.click(play_all, playlist, [audio, now_playing], show_progress="hidden")
        # `stop` fires when a clip reaches its end, so the playlist plays through.
        audio.stop(lambda items, playing: player(next_playable(items, clips, after=playing)),
                   [playlist, now_playing], [audio, now_playing], show_progress="hidden")
        save_btn.click(save, [playlist, name], [saved, download])
        open_btn.click(open_saved, saved,
                       [playlist, name, audio, now_playing, download]).success(**show)
        # Refresh on page load, so playlists saved earlier in this run are listed.
        app.load(lambda: gr.Dropdown(choices=list_playlists(playlist_dir)), None, saved)
    return app


def find_indexes(default: Path) -> dict[str, Path]:
    """Menu label -> index file, with the default model first."""
    others = sorted(p for p in default.parent.glob("*.npz") if p != default)
    return {p.stem: p for p in [default, *others] if p.exists()}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="vibe_search.app", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--tracks", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--matches", type=Path, default=MATCHES_CSV)
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument("--port", type=int, help="default: first free port from 7860")
    parser.add_argument("--no-browser", action="store_true", help="don't open a browser tab")
    args = parser.parse_args(argv)

    for path, step in ((args.tracks, "vibe_search.ingest"), (args.matches, "vibe_search.audio"),
                       (args.index, "vibe_search.embed")):
        if not path.exists():
            parser.exit(1, f"{path} not found. Run `python -m {step}` first (see README).\n")

    # Loading a model takes several seconds, so keep each one after first use.
    @lru_cache(maxsize=None)
    def get_searcher(path: Path) -> Searcher:
        return Searcher(path, args.tracks, args.device)

    print("Loading the model...")
    print(f"Playlists can use {len(get_searcher(args.index).index.track_ids)} tracks.")
    app = build_app(find_indexes(args.index), dict(matched_clips(args.matches)), get_searcher)
    # Listens on 127.0.0.1 only, so nobody else on the network can open it.
    app.launch(server_name="127.0.0.1", server_port=args.port, inbrowser=not args.no_browser,
               css=CSS, theme=gr.themes.Soft(), footer_links=[])


if __name__ == "__main__":
    main()
