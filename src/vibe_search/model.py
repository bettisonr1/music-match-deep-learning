"""Step 3b: our own mini-CLAP, a small audio-text contrastive model.

    spectrogram -> AST (pretrained)        -> projection -> 256-d unit vector \
                                                                              cosine similarity
    caption     -> DistilBERT (pretrained) -> projection -> 256-d unit vector /

Neither pretrained encoder knows the other exists: AST learned to recognise
sounds, DistilBERT learned English. The projections are new, and training
teaches them to put matching audio and text in the same place.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vibe_search.mel import SAMPLE_RATE, LogMel, eval_windows, normalise

AUDIO_ENCODER = "MIT/ast-finetuned-audioset-10-10-0.4593"
TEXT_ENCODER = "distilbert/distilbert-base-uncased"
EMBED_DIM = 256
MAX_TOKENS = 64
MAX_LOGIT_SCALE = math.log(100)


class Projection(nn.Module):
    """Maps an encoder's 768 features into the shared space."""

    def __init__(self, dim_in: int, dim_out: int = EMBED_DIM, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(dim_in), nn.Linear(dim_in, 512), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(512, dim_out))

    def forward(self, x):
        # Unit length, so a dot product between two embeddings is their cosine similarity.
        return F.normalize(self.net(x), dim=-1)


class MiniClap(nn.Module):
    def __init__(self, dropout: float = 0.2, temperature: float = 0.07, encoders=None):
        super().__init__()
        if encoders is None:
            from transformers import AutoModel

            encoders = AutoModel.from_pretrained(AUDIO_ENCODER), AutoModel.from_pretrained(TEXT_ENCODER)
        self.audio_encoder, self.text_encoder = encoders
        self.audio_proj = Projection(self.audio_encoder.config.hidden_size, dropout=dropout)
        self.text_proj = Projection(self.text_encoder.config.hidden_size, dropout=dropout)
        # The temperature sharpens the softmax in the loss. It is learned, and
        # stored as log(1/temperature) so that it always stays positive (as in CLIP).
        self.logit_scale = nn.Parameter(torch.tensor(math.log(1 / temperature)))

    def audio_features(self, mels):
        """(B, 1024, 128) normalised log-mels -> (B, 768)."""
        return self.audio_encoder(mels).pooler_output

    def text_features(self, input_ids, attention_mask):
        """Average the token vectors, ignoring padding."""
        hidden = self.text_encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
        mask = attention_mask.unsqueeze(-1).to(hidden.dtype)
        return (hidden * mask).sum(1) / mask.sum(1).clamp(min=1)

    def freeze_encoders(self, unfreeze_last: int = 0) -> None:
        """Freeze both encoders except their last `unfreeze_last` layers.

        Early layers hold general skills (edges in a spectrogram, grammar) that
        we want to keep; the last layers are the most specific to the old task,
        so they gain the most from being adapted.
        """
        for encoder in (self.audio_encoder, self.text_encoder):
            encoder.requires_grad_(False)
            if unfreeze_last:
                for layer in encoder_layers(encoder)[-unfreeze_last:]:
                    layer.requires_grad_(True)
        if unfreeze_last and hasattr(self.audio_encoder, "layernorm"):
            self.audio_encoder.layernorm.requires_grad_(True)


def encoder_layers(encoder) -> nn.ModuleList:
    """The encoder's stack of transformer blocks. Its attribute name differs
    between models and transformers versions, so find it by shape."""
    n = encoder.config.num_hidden_layers
    for module in encoder.modules():
        if isinstance(module, nn.ModuleList) and len(module) == n:
            return module
    raise ValueError(f"no stack of {n} layers in {type(encoder).__name__}")


def contrastive_loss(audio: torch.Tensor, text: torch.Tensor, logit_scale: torch.Tensor):
    """CLIP's symmetric contrastive loss (InfoNCE). Row i of each input is a pair.

    Compare every clip in the batch with every caption: a B x B grid whose
    diagonal holds the true pairs. Each row is then a B-way classification
    problem, "which caption belongs to this clip?", and each column is the
    reverse. So cross-entropy with the labels 0, 1, ..., B-1 does the job.

    The other B-1 items act as the wrong answers ("negatives"), which is why a
    bigger batch is a harder and more useful task. It also means that gradient
    accumulation doesn't replace a big batch: it adds steps, not negatives.

    A guessing model scores ln(B), about 5.5 for B = 256. If the loss sits
    there, nothing is being learned.
    """
    logits = logit_scale.clamp(max=MAX_LOGIT_SCALE).exp() * audio @ text.T
    labels = torch.arange(len(logits), device=logits.device)
    return (F.cross_entropy(logits, labels) + F.cross_entropy(logits.T, labels)) / 2


def tokenise(tokenizer, texts: list[str], device) -> dict:
    batch = tokenizer(texts, padding=True, truncation=True, max_length=MAX_TOKENS, return_tensors="pt")
    return {k: batch[k].to(device) for k in ("input_ids", "attention_mask")}


def save_model(model: MiniClap, folder: Path, info: dict) -> None:
    """Save only the weights that training changed. The frozen ones are
    identical to the public checkpoints, so there is no point storing them."""
    folder.mkdir(parents=True, exist_ok=True)
    trainable = {n for n, p in model.named_parameters() if p.requires_grad}
    state = {n: p.detach().cpu() for n, p in model.named_parameters() if n in trainable}
    torch.save(state, folder / "mini_clap.pt")
    (folder / "info.json").write_text(json.dumps(info, indent=2))


def load_model(folder: Path, encoders=None) -> MiniClap:
    model = MiniClap(encoders=encoders)
    # weights_only: a .pt file is a pickle, which could otherwise run code when loaded.
    state = torch.load(folder / "mini_clap.pt", map_location="cpu", weights_only=True)
    unknown = model.load_state_dict(state, strict=False).unexpected_keys
    if unknown:
        raise ValueError(f"{folder} doesn't fit this model: {unknown[:3]}")
    return model


class MiniClapEmbedder:
    """The same interface as `embed.Clap`, so search and evaluation work with
    either model without knowing which one they have."""

    sample_rate = SAMPLE_RATE

    def __init__(self, folder: str | Path, device: str | None = None):
        from transformers import AutoTokenizer

        from vibe_search.embed import pick_device

        self.model_name = str(folder)
        self.device = device or pick_device()
        self.model = load_model(Path(folder)).to(self.device).eval()
        self.tokenizer = AutoTokenizer.from_pretrained(TEXT_ENCODER)
        self.log_mel = LogMel()

    @torch.no_grad()
    def embed_text(self, texts: list[str]) -> np.ndarray:
        feats = self.model.text_features(**tokenise(self.tokenizer, texts, self.device))
        return self.model.text_proj(feats).float().cpu().numpy()

    @torch.no_grad()
    def embed_mel(self, mel: torch.Tensor) -> np.ndarray:
        """One vector per clip: embed each 10 s window, average, renormalise."""
        windows = normalise(eval_windows(mel)).to(self.device)
        vecs = self.model.audio_proj(self.model.audio_features(windows))
        return F.normalize(vecs.mean(0), dim=-1).float().cpu().numpy()

    def embed_audio(self, wave: np.ndarray) -> np.ndarray:
        # A spectrogram needs at least one 25 ms frame.
        wave = np.pad(wave, (0, max(0, 400 - len(wave))))
        return self.embed_mel(self.log_mel(torch.tensor(wave)[None])[0])
