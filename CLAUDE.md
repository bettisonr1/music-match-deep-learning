# vibe-search

Text-to-music search over my own Spotify library: type a vibe ("rainy day jazz, slow and warm") and get matching tracks.
Learning project alongside the NVIDIA Generative AI Multimodal certification (contrastive learning, audio-text embeddings, deployment).

See `PLAN.md` for the phased roadmap.

## Key constraints
- Spotify does NOT provide audio. Do not rip or download audio from Spotify. Use Spotify for metadata only.
- Spotify's Developer Terms prohibit using Spotify content to train ML models; Spotify metadata is used for ingest/display only.
- Audio comes from legal sources: the user's own local files, or 30s previews from Deezer / iTunes Search APIs (check their terms; personal, non-commercial use).
- Spotify audio-features / recommendations / preview_url endpoints are restricted for new apps (as of late 2024); verify current docs before relying on them.

## Layout
- `src/vibe_search/` : package (ingest, audio, embed, search, app)
- `data/` : local caches (library.csv, audio/, embeddings). Git-ignored; never commit audio or credentials.
- `notebooks/` : exploration and evaluation
- `tests/` : unit tests

## Conventions
- Python 3.11+, PyTorch, `transformers` (LAION-CLAP), FAISS or NumPy for vector search, Gradio for UI.
- Secrets (Spotify client id/secret) live in `.env`, never in code or git.
- Keep each phase runnable on its own with a CLI entrypoint.
- The learning goal matters: prefer clear code over clever code, and explain non-obvious ML choices in comments.
