# music-match-deep-learning

Search your music library by vibe: type "rainy day jazz, slow and warm" and get matching tracks, using audio-text (CLAP-style) embeddings. A learning project alongside the NVIDIA Generative AI Multimodal certification.

Status: step 1 (track list + preview audio). See [PLAN.md](PLAN.md).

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

# 1c. Find iTunes/Deezer 30s previews -> data/audio/ and data/matches.csv
python -m vibe_search.audio --limit 10   # trial run first
python -m vibe_search.audio              # the rest (about 3s per track; safe to re-run)
```

Check the "lowest-confidence matches" it prints, and look through `data/matches.csv`
for unmatched tracks. The target is at least 70% of the subset with a clip.

Run the tests with `pytest`.
