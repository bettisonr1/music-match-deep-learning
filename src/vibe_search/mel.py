"""Turn waveforms into log-mel spectrograms, the "image" our audio encoder reads.

A raw 10 s clip at 16 kHz is 160,000 numbers in which pitch and timbre are only
implicit. A log-mel spectrogram makes them explicit:

  1. slice the audio into short overlapping frames (25 ms, every 10 ms)
  2. Fourier-transform each frame: how much energy is at each frequency?
  3. pool the 257 frequency bins into 128 "mel" bands, narrow at low pitch and
     wide at high pitch, like human hearing
  4. take the log, because loudness is perceived roughly logarithmically

Our encoder (AST) was pretrained on spectrograms made with exactly the settings
below (Kaldi's "fbank"), so we must reproduce them. Feeding a pretrained model
inputs that are scaled or framed differently is a classic silent bug: nothing
crashes, the features are just worse.
"""

from __future__ import annotations

import math

import torch

SAMPLE_RATE = 16_000  # what AST was trained on (CLAP uses 48 kHz)
N_MELS = 128
FRAME_LEN = 400       # 25 ms
FRAME_HOP = 160       # 10 ms -> 100 frames per second
N_FFT = 512
PREEMPHASIS = 0.97    # boosts high frequencies, which are naturally quieter
WINDOW_FRAMES = 1024  # AST's input length: 10.24 s

# Mean and std of log-mels over AudioSet, from AST's own preprocessing config.
# Inputs are scaled to about mean 0, std 0.5, as during AST's pretraining.
AST_MEAN = -4.2677393
AST_STD = 4.5689974


def _hz_to_mel(hz):
    return 1127.0 * torch.log1p(torch.as_tensor(hz, dtype=torch.float64) / 700.0)


def mel_filterbank() -> torch.Tensor:
    """(257, 128) matrix of triangular filters: FFT bins in, mel bands out."""
    edges = torch.linspace(float(_hz_to_mel(20.0)), float(_hz_to_mel(SAMPLE_RATE / 2)), N_MELS + 2,
                           dtype=torch.float64)
    left, centre, right = edges[:-2], edges[1:-1], edges[2:]
    bin_mels = _hz_to_mel(torch.arange(N_FFT // 2 + 1) * SAMPLE_RATE / N_FFT)[:, None]
    up = (bin_mels - left) / (centre - left)
    down = (right - bin_mels) / (right - centre)
    bank = torch.minimum(up, down).clamp(min=0)
    bank[-1] = 0  # Kaldi ignores the Nyquist bin
    return bank.float()


class LogMel(torch.nn.Module):
    """Batch of waveforms (B, samples) in [-1, 1] -> log-mels (B, frames, 128).

    A module so that `.to("cuda")` moves its buffers: on a GPU this processes
    many clips at once, which keeps Colab's two slow CPU cores out of the way.
    """

    def __init__(self):
        super().__init__()
        self.register_buffer("window", torch.hann_window(FRAME_LEN, periodic=False))
        self.register_buffer("bank", mel_filterbank())

    @torch.no_grad()
    def forward(self, wave: torch.Tensor) -> torch.Tensor:
        frames = wave.float().unfold(-1, FRAME_LEN, FRAME_HOP)
        frames = frames - frames.mean(-1, keepdim=True)
        previous = torch.cat([frames[..., :1], frames[..., :-1]], dim=-1)
        frames = (frames - PREEMPHASIS * previous) * self.window
        power = torch.fft.rfft(frames, n=N_FFT).abs() ** 2
        return torch.log((power @ self.bank).clamp(min=torch.finfo(torch.float32).eps))


def normalise(mel: torch.Tensor) -> torch.Tensor:
    return (mel - AST_MEAN) / (2 * AST_STD)


def take_window(mel: torch.Tensor, start: int = 0) -> torch.Tensor:
    """A fixed (1024, 128) window beginning at `start`, zero-padded at the end if short."""
    piece = mel[start:start + WINDOW_FRAMES]
    return torch.nn.functional.pad(piece, (0, 0, 0, WINDOW_FRAMES - len(piece)))


def eval_windows(mel: torch.Tensor) -> torch.Tensor:
    """Every ~10 s window of a clip, (n, 1024, 128). At evaluation time we embed
    them all and average, so results are deterministic and use the whole clip."""
    # Drop a trailing scrap under 3 s (300 frames), unless it is all there is.
    starts = [s for s in range(0, len(mel), WINDOW_FRAMES) if len(mel) - s >= 300] or [0]
    return torch.stack([take_window(mel, s) for s in starts])


def random_start(n_frames: int, generator: torch.Generator | None = None) -> int:
    """Random crop position: free data augmentation, a different 10 s every epoch."""
    slack = max(0, n_frames - WINDOW_FRAMES)
    return int(torch.randint(slack + 1, (1,), generator=generator))


def n_frames(n_samples: int) -> int:
    return max(0, 1 + math.floor((n_samples - FRAME_LEN) / FRAME_HOP))
