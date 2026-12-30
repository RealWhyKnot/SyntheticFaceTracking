from __future__ import annotations

import math
from dataclasses import dataclass
from typing import override

import torch
from clips import SAMPLE_RATE, SAMPLES_PER_FRAME
from torch import Tensor, nn
from torch_ops import irfft, rfft

WINDOW = 400
HOP = SAMPLES_PER_FRAME // 2
FFT_SIZE = 512
MEL_BANDS = 40
MEL_LOW_HZ = 60.0
MEL_HIGH_HZ = 7200.0
LOG_FLOOR = 1e-5


@dataclass(frozen=True)
class ModelShape:
    hidden: int
    layers: int
    outputs: int
    conv_kernel: int = 5
    cmn_alpha: float = 0.005
    use_delta: bool = True

    def input_channels(self) -> int:
        return MEL_BANDS * (1 + int(self.cmn_alpha > 0.0) + int(self.use_delta))


def hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filters() -> Tensor:
    low, high = hz_to_mel(MEL_LOW_HZ), hz_to_mel(MEL_HIGH_HZ)
    points = [mel_to_hz(low + (high - low) * step / (MEL_BANDS + 1)) for step in range(MEL_BANDS + 2)]
    filters = torch.zeros(MEL_BANDS, FFT_SIZE // 2 + 1, dtype=torch.float64)
    for band in range(MEL_BANDS):
        left, centre, right = points[band : band + 3]
        for fft_bin in range(FFT_SIZE // 2 + 1):
            hz = fft_bin * SAMPLE_RATE / FFT_SIZE
            weight = min((hz - left) / (centre - left), (right - hz) / (right - centre))
            filters[band, fft_bin] = max(0.0, weight)
    return filters.float()


def hann_window() -> Tensor:
    return torch.tensor([0.5 - 0.5 * math.cos(2.0 * math.pi * index / WINDOW) for index in range(WINDOW)])


def causal_ema(values: Tensor, alpha: float) -> Tensor:
    length = values.shape[1]
    fft_size = 1 << (2 * length - 1).bit_length()
    steps = torch.arange(length, device=values.device, dtype=torch.float32)
    kernel = alpha * ((1.0 - alpha) ** steps)
    spectrum = rfft(values.float(), size=fft_size, dim=1)
    response = rfft(kernel, size=fft_size)[None, :, None]
    result = irfft(spectrum * response, size=fft_size, dim=1)[:, :length, :]
    return result.to(values.dtype)


class Features(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("window", hann_window(), persistent=False)
        self.register_buffer("filters", mel_filters(), persistent=False)

    @override
    def forward(self, audio: Tensor) -> Tensor:
        padded = nn.functional.pad(audio, (WINDOW - HOP, 0))
        frames = padded.unfold(-1, WINDOW, HOP) * self.get_buffer("window")
        complex_spec = rfft(frames, size=FFT_SIZE)
        power = complex_spec.abs().square()
        return torch.log(power @ self.get_buffer("filters").T + LOG_FLOOR)


@dataclass(frozen=True)
class StatefulHidden:
    hidden: Tensor
    state: Tensor


class SpeechFace(nn.Module):
    def __init__(self, shape: ModelShape, dropout: float = 0.15, input_dropout: float = 0.05) -> None:
        super().__init__()
        self.shape = shape
        self.features = Features()
        self.register_buffer("mean", torch.zeros(MEL_BANDS))
        self.register_buffer("scale", torch.ones(MEL_BANDS))
        self.input_drop = nn.Dropout(input_dropout)
        self.encode = nn.Conv1d(shape.input_channels(), shape.hidden, kernel_size=shape.conv_kernel, stride=2)
        self.memory = nn.GRU(
            shape.hidden,
            shape.hidden,
            shape.layers,
            batch_first=True,
            dropout=dropout if shape.layers > 1 else 0.0,
        )
        self.output_drop = nn.Dropout(dropout)
        self.decode = nn.Linear(shape.hidden, shape.outputs)

    @override
    def forward(self, audio: Tensor) -> Tensor:
        return self.decode(self.output_drop(self.encode_hidden(audio)))

    def encode_hidden(self, audio: Tensor) -> Tensor:
        return self.encode_hidden_stateful(audio).hidden

    def encode_hidden_stateful(self, audio: Tensor, state: Tensor | None = None) -> StatefulHidden:
        return self.from_mel_hidden_stateful(self.features(audio), state)

    def from_mel(self, mel: Tensor) -> Tensor:
        return self.decode(self.output_drop(self.from_mel_hidden(mel)))

    def from_mel_hidden(self, mel: Tensor) -> Tensor:
        return self.from_mel_hidden_stateful(mel).hidden

    def from_mel_hidden_stateful(self, mel: Tensor, state: Tensor | None = None) -> StatefulHidden:
        normalised = (mel - self.get_buffer("mean")) * self.get_buffer("scale")
        parts: list[Tensor] = [normalised]
        if self.shape.cmn_alpha > 0.0:
            parts.append(normalised - causal_ema(normalised, self.shape.cmn_alpha))
        if self.shape.use_delta:
            previous = nn.functional.pad(normalised[:, :-1, :], (0, 0, 1, 0))
            parts.append(normalised - previous)
        stacked = torch.cat(parts, dim=-1) if len(parts) > 1 else normalised
        transposed = self.input_drop(stacked).transpose(1, 2)
        if self.shape.conv_kernel > 2:
            transposed = nn.functional.pad(transposed, (self.shape.conv_kernel - 2, 0))
        hidden = nn.functional.silu(self.encode(transposed).transpose(1, 2))
        remembered: Tensor
        next_state: Tensor
        remembered, next_state = self.memory(hidden, state)
        return StatefulHidden(hidden=remembered, state=next_state)


@dataclass(frozen=True)
class AuxPredictions:
    phones: Tensor
    emotions: Tensor


class AuxHeads(nn.Module):
    def __init__(self, hidden: int, phone_count: int, emotion_count: int) -> None:
        super().__init__()
        self.phone = nn.Linear(hidden, phone_count)
        self.emotion = nn.Linear(hidden, emotion_count)

    @override
    def forward(self, hidden: Tensor) -> AuxPredictions:
        return AuxPredictions(self.phone(hidden), self.emotion(hidden))
