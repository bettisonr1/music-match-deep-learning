# Plan: Text-to-music search over my Spotify library

## Goal
Type a natural-language "vibe" and retrieve matching tracks from my own library, using audio-text embeddings (CLAP-style). Then train my own mini version and compare against the pretrained model.

## Architecture (one line)
Spotify metadata -> match to legal audio (local files / Deezer / iTunes previews) -> audio encoder -> vectors in index <- text encoder <- query -> top-K tracks in a UI.

## Phase 0: Setup (0.5 day)
- Python env, repo, `.env` for Spotify credentials, `.gitignore` for `data/` and `.env`.
- Register a Spotify developer app (note: dev-mode user limits).
- Done when: environment imports torch, transformers, and spotipy (or plain requests).

## Phase 1: Library ingest (0.5 day)
- Spotify OAuth (`user-library-read`), fetch saved tracks into `data/library.csv` (id, title, artist, album, duration, artist genres).
- Done when: CSV has my full library; subset of 300-500 tracks chosen for the MVP.

## Phase 2: Audio acquisition (1 day)
- Preferred: local audio files I own. Fallback: match title+artist+duration to Deezer/iTunes 30s previews and cache to `data/audio/`.
- Log match rate and unmatched tracks in `data/matches.csv`.
- Done when: >=70% of the subset has an audio clip, with mismatches spot-checked.

## Phase 3: Embeddings + search MVP (1-2 days)
- Pretrained LAION-CLAP: embed audio clips, store vectors + track ids (NumPy or FAISS).
- Text query -> embedding -> cosine top-K.
- CLI: `python -m vibe_search.search "dreamy shoegaze"`.
- Done when: sensible results for a handful of hand-tried queries.

## Phase 4: UI (0.5 day)
- Gradio app: query box, results with title/artist/score, link to open in Spotify, optional audio preview player.

## Phase 5: Evaluation (1 day)
- Write 30-50 test queries; hand-judge top-10 relevance (precision@10).
- Baselines: tag-only search (Spotify artist genres / Last.fm tags embedded with a sentence encoder) and a hybrid of audio + tags.
- Record results in `notebooks/eval.ipynb` and the README.

## Phase 6: Train my own mini-CLAP (1-2 weekends)
- Dataset: MusicCaps or Song Describer (check licenses); mel spectrograms; audio encoder (pretrained CNN/AST) + DistilBERT; symmetric contrastive loss.
- Evaluate: text<->audio Recall@K, zero-shot genre on GTZAN.
- Swap into the search app and compare against pretrained CLAP on my queries.

## Phase 7: Stretch
- Music-to-music similarity / playlist generation via clustering.
- Optimize inference (fp16, ONNX/TensorRT) and benchmark.
- Serve the model behind an API endpoint (NIM/Triton) for the certification topics.

## Risks and open questions
- Preview match quality (wrong versions, live/remaster mismatches).
- 30s previews may not represent the whole track.
- Spotify dev-mode restrictions and terms; keep use personal and non-commercial.
- GPU availability for Phase 6 (Colab/Kaggle is enough).

## Definition of done (MVP)
A working Gradio app that returns sensible top-10 tracks for a text vibe over >=300 of my tracks, with an evaluation table comparing audio search against tag-only search.
