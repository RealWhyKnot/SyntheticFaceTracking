from __future__ import annotations

from itertools import pairwise

import numpy as np
from clips import SAMPLES_PER_FRAME, Clip, FloatArray
from expressions import INDEX

MAX_LAG = 24
BANDS = 16
WINDOW = 400
FFT_SIZE = 512
RIDGE = 30.0
MIN_FRAMES = 600
SPEECH_CHANNELS = [INDEX[name] for name in ("JawDrop", "LipFunnelerLb", "LowerLipDepressorL", "LipPuckerL")]
BIN_EDGES = np.geomspace(4, 220, BANDS + 1).astype(int)
HANN = np.hanning(WINDOW).astype(np.float32)


def spectrum(audio: np.ndarray) -> FloatArray:
    samples = audio.astype(np.float32) / 32768.0
    half = WINDOW // 2
    padded = np.concatenate([np.zeros(half, np.float32), samples, np.zeros(half, np.float32)])
    windows = np.lib.stride_tricks.sliding_window_view(padded, WINDOW)[SAMPLES_PER_FRAME::SAMPLES_PER_FRAME]
    power = np.abs(np.fft.rfft(windows * HANN, FFT_SIZE)) ** 2
    bands = [power[:, low : max(high, low + 1)].mean(axis=1) for low, high in pairwise(BIN_EDGES)]
    return np.log(np.stack(bands, axis=1) + 1e-4).astype(np.float32)


def standardise(values: FloatArray) -> FloatArray:
    result = (values - values.mean(axis=0)) / (values.std(axis=0) + 1e-6)
    return result.astype(np.float32)


def lag_curve(clip: Clip) -> FloatArray | None:
    heard = standardise(spectrum(clip.audio))
    face = clip.face[:, SPEECH_CHANNELS]
    count = len(heard)
    if count < MIN_FRAMES or bool(np.any(face.std(axis=0) < 1e-4)):
        return None
    face = standardise(face)
    half, tail = count // 2, count - MAX_LAG - 4
    if half < 100 or tail - half < 100:
        return None
    first, second = heard[4:half], heard[half:tail]
    eye = np.eye(first.shape[1], dtype=np.float32)
    solver = np.linalg.solve(first.T @ first + np.float32(RIDGE) * eye, first.T)
    lags = MAX_LAG + 1
    channels = len(SPEECH_CHANNELS)
    y1 = np.stack([face[4 + lag : half + lag] for lag in range(lags)], axis=1).reshape(half - 4, lags * channels)
    y2 = np.stack([face[half + lag : tail + lag] for lag in range(lags)], axis=1)
    predicted = (second @ (solver @ y1)).reshape(tail - half, lags, channels)
    pred_c = predicted - predicted.mean(axis=0, keepdims=True)
    act_c = y2 - y2.mean(axis=0, keepdims=True)
    denom = np.sqrt((pred_c * pred_c).sum(axis=0) * (act_c * act_c).sum(axis=0))
    safe = np.where(denom > 1e-12, denom, 1.0)
    scores = np.where(denom > 1e-12, (pred_c * act_c).sum(axis=0) / safe, 0.0)
    return scores.mean(axis=1).astype(np.float32)


def face_delays(clips: list[Clip], curves: list[FloatArray | None]) -> list[int]:
    by_speaker: dict[str, list[FloatArray]] = {}
    for clip, curve in zip(clips, curves, strict=True):
        if curve is not None:
            by_speaker.setdefault(clip.speaker, []).append(curve)
    delays: list[int] = []
    for clip, curve in zip(clips, curves, strict=True):
        siblings = by_speaker.get(clip.speaker, [])
        if not siblings:
            delays.append(0)
            continue
        shared = np.mean(siblings, axis=0)
        delays.append(int(np.argmax(shared if curve is None else shared + curve)))
    return delays


def shift_face(clip: Clip, delay: int) -> Clip:
    if delay == 0:
        return clip
    face = np.roll(clip.face, -delay, axis=0)
    valid = np.roll(clip.valid, -delay)
    if delay > 0:
        valid[-delay:] = False
    else:
        valid[:-delay] = False
    return Clip(clip.speaker, clip.audio, face, valid, clip.channels, clip.stem, clip.phones, clip.emotion)
