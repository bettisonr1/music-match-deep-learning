# music-match-deep-learning

Search your music library by vibe: type "rainy day jazz, slow and warm" and get matching tracks, using audio-text (CLAP-style) embeddings. A learning project alongside the NVIDIA Generative AI Multimodal certification.

Status: step 2 (pretrained CLAP baseline). See [PLAN.md](PLAN.md).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env   # then fill in your Spotify app credentials
```

Spotify app (one-off, about 10 minutes): create an app in the
[Spotify Developer Dashboard](https://developer.spotify.com/dashboard), tick "Web API",
and add the redirect URI `http://127.0.0.1:8888/callback` (Spotify rejects `localhost`).
Development mode needs a Premium account.

## Step 1: track list and audio

```bash
# 1a. Liked Songs -> data/library.csv (first run opens a browser to approve access)
python -m vibe_search.ingest spotify
#     ...or skip Spotify with your own CSV that has title,artist columns:
python -m vibe_search.ingest csv my_tracks.csv

# 1b. Pick a reproducible 200-track subset -> data/subset.csv
python -m vibe_search.ingest subset --n 200

# 1c. Find Deezer/iTunes 30s previews -> data/audio/ and data/matches.csv
python -m vibe_search.audio --limit 10   # trial run first
python -m vibe_search.audio              # the rest (about 1s per track; safe to re-run)
```

Check the "lowest-confidence matches" it prints, and look through `data/matches.csv`
for unmatched tracks. The target is at least 70% of the subset with a clip.

## Step 2: pretrained CLAP baseline

Needs ffmpeg to decode the clips (`brew install ffmpeg`). The first run downloads
the CLAP model (about 800 MB) from Hugging Face. On an M-series Mac it runs on the GPU via `mps`.

```bash
# 2a. Embed every matched clip -> data/embeddings/clap.npz
python -m vibe_search.embed

# 2b. Search by vibe
python -m vibe_search.search "rainy day jazz, slow and warm" "angry fast punk" -k 10

# 2c. Evaluate: run the queries in eval/queries.txt (edit them to suit your library)...
python -m vibe_search.evaluate run --name clap-baseline
#     ...mark each row of data/judgments.csv as relevant 1 or 0, then score
python -m vibe_search.evaluate score --name clap-baseline
```

Judgments are stored per (query, track) pair, so a later model only needs its new
pairs judged. To try another checkpoint, write to a different index file:
`python -m vibe_search.embed --model laion/clap-htsat-unfused --out data/embeddings/clap-general.npz`.

Run the tests with `pytest`.

## Use the whole library

Steps 1 and 2 start with a 200-track subset. To search and make playlists from everything:

```bash
# Only if data/library.csv doesn't have all your Liked Songs yet
python -m vibe_search.ingest spotify --no-genres

# caffeinate keeps the Mac awake while the command runs
caffeinate -i python -m vibe_search.audio --tracks data/library.csv
caffeinate -i python -m vibe_search.embed
```

You can stop either long command with Ctrl-C and run it again to carry on. Both skip tracks
that are already done, so the same commands also pick up songs you like later. Allow about
1 MB of disk per track.

`data/subset.csv` stays the evaluation set: `vibe_search.evaluate` searches only those tracks,
however many are in the index, so its scores remain comparable. Search and the playlist app
use everything in `data/library.csv`.

## Step 4: playlist app

A local web app: describe a mood, get a playlist from your library, listen to the
previews, remove what doesn't fit, and save it. It needs the files from steps 1 and 2.

```bash
pip install -e ".[dev]"      # again, to pick up Gradio
python -m vibe_search.app    # opens in your browser
```

Saved playlists are CSV files in `data/playlists/`. If `data/embeddings/` holds more than
one index, the app shows a menu to switch between models.
