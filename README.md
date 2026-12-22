# music-match-deep-learning

Search your music library by vibe: type "rainy day jazz, slow and warm" and get matching tracks, using audio-text (CLAP-style) embeddings. A learning project alongside the NVIDIA Generative AI Multimodal certification.

Status: step 3 (training our own model). CLAP baseline: precision@10 of 0.59 over 32 queries. See [PLAN.md](PLAN.md).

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

## Step 3: train our own mini-CLAP

[Open the guided notebook in Colab](https://colab.research.google.com/github/bettisonr1/music-match-deep-learning/blob/main/notebooks/train_mini_clap.ipynb)
and work through it on a GPU runtime. It runs these commands and explains each one:

```bash
pip install -e ".[train]"
python -m vibe_search.prepare           # captioned clips -> spectrograms (about 11 GB)
python -m vibe_search.train heads       # stage 1: projections only, encoders frozen
python -m vibe_search.train finetune    # stage 2: also the encoders' last 2 layers
python -m vibe_search.retrieval models/mini-clap   # Recall@K on Song Describer
```

Then, on your Mac, search your own library with it and compare with CLAP:

```bash
python -m vibe_search.embed --model models/mini-clap --out data/embeddings/mini-clap.npz
python -m vibe_search.evaluate run --name mini-clap --index data/embeddings/mini-clap.npz
#     ...judge the new rows in data/judgments.csv, then
python -m vibe_search.evaluate compare clap-baseline mini-clap
```

Training data: [LP-MusicCaps-MTT](https://huggingface.co/datasets/seungheondoh/LP-MusicCaps-MTT)
captions on MagnaTagATune clips. Test data: [Song Describer](https://zenodo.org/records/10072001)
(CC BY-SA 4.0). For personal, non-commercial study; don't redistribute the audio.

Run the tests with `pytest`.
