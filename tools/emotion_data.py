from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from augment import apply_mic_eq, apply_room_reverb, coloured_noise, silent_room_audio
from clips import SAMPLE_RATE, SAMPLES_PER_FRAME, load_clip
from dataset import DEV_SPEAKERS, TEST_SPEAKERS
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as nn_func
from torch_ops import from_numpy

EMOTION_CHANNELS: tuple[str, ...] = (
    "neutral",
    "happy",
    "angry",
    "sad",
    "contempt",
    "surprise",
    "fear",
    "disgust",
    "arousal",
)
EMOTION_COUNT = 8
OUTPUT_COUNT = 9
WINDOW_FRAMES = 250
EMOTION_BASE_AROUSAL = (0.06, 0.72, 0.88, 0.24, 0.42, 0.90, 0.85, 0.60)
BEAT_CLASS_PROBS = (0.16, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12, 0.12)
MELD_CLASSES = (0, 1, 2, 3, 5, 6, 7)
MELD_CLASS_PROBS = (0.22, 0.13, 0.13, 0.13, 0.13, 0.13, 0.13)


@dataclass
class EmotionCorpus:
    audio: NDArray[np.int16]
    offsets: NDArray[np.int64]
    labels: NDArray[np.int64]
    by_class: dict[int, NDArray[np.int64]]


@dataclass(frozen=True)
class BeatSplits:
    train: EmotionCorpus
    dev: EmotionCorpus


@dataclass(frozen=True)
class EmotionBatch:
    clean: Tensor
    noisy: Tensor
    labels: Tensor


@dataclass(frozen=True)
class FrameTargets:
    probs: Tensor
    arousal: Tensor
    voiced: Tensor


def load_beat_train_corpus(pseudo_dir: Path) -> BeatSplits:
    audio = cast("NDArray[np.int16]", np.load(pseudo_dir / "beat_train_audio.npy", mmap_mode="r"))
    frame_offs = cast("NDArray[np.int64]", np.load(pseudo_dir / "beat_train_offsets.npy"))
    sample_offs = frame_offs * SAMPLES_PER_FRAME
    emotions = cast("NDArray[np.int64]", np.load(pseudo_dir / "beat_train_emotions.npy")).astype(np.int64)
    meta = cast("dict[str, object]", json.loads((pseudo_dir / "beat_train_meta.json").read_text(encoding="utf-8")))
    speakers = cast("list[str]", meta["speakers"])
    dev_set = set(DEV_SPEAKERS)
    test_set = set(TEST_SPEAKERS)

    train_by: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    dev_by: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    min_samples = WINDOW_FRAMES * SAMPLES_PER_FRAME
    for cid, (spk, emo) in enumerate(zip(speakers, emotions, strict=True)):
        if spk in test_set or int(sample_offs[cid + 1] - sample_offs[cid]) < min_samples:
            continue
        target = dev_by if spk in dev_set else train_by
        target[int(emo)].append(cid)

    train_corpus = EmotionCorpus(
        audio=audio,
        offsets=sample_offs,
        labels=emotions,
        by_class={cls: np.asarray(vals, dtype=np.int64) for cls, vals in train_by.items() if vals},
    )
    dev_corpus = EmotionCorpus(
        audio=audio,
        offsets=sample_offs,
        labels=emotions,
        by_class={cls: np.asarray(vals, dtype=np.int64) for cls, vals in dev_by.items() if vals},
    )
    return BeatSplits(train=train_corpus, dev=dev_corpus)


def load_meld_corpus(meld_cache: Path, split: str) -> EmotionCorpus:
    audio = cast("NDArray[np.int16]", np.load(meld_cache / f"{split}_audio.npy", mmap_mode="r"))
    offsets = cast("NDArray[np.int64]", np.load(meld_cache / f"{split}_offsets.npy")).astype(np.int64)
    labels = cast("NDArray[np.int64]", np.load(meld_cache / f"{split}_labels.npy")).astype(np.int64)
    by_class: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    for cid, emo in enumerate(labels):
        if int(offsets[cid + 1] - offsets[cid]) >= SAMPLE_RATE // 2:
            by_class[int(emo)].append(cid)
    return EmotionCorpus(
        audio=audio,
        offsets=offsets,
        labels=labels,
        by_class={cls: np.asarray(vals, dtype=np.int64) for cls, vals in by_class.items() if vals},
    )


def load_beat_test_clips(beat_dir: Path) -> list[tuple[NDArray[np.int16], int]]:
    prefixes = tuple(f"{spk.split('-')[1]}_" for spk in TEST_SPEAKERS)
    files = sorted(path for path in beat_dir.glob("*.npz") if path.name.startswith(prefixes))
    with ThreadPoolExecutor(max_workers=16) as pool:
        clips = list(pool.map(load_clip, files))
    return [(clip.audio, int(clip.emotion)) for clip in clips if len(clip.audio) >= WINDOW_FRAMES * SAMPLES_PER_FRAME]


def corpus_to_eval_items(corpus: EmotionCorpus, max_per_class: int) -> list[tuple[NDArray[np.int16], int]]:
    items: list[tuple[NDArray[np.int16], int]] = []
    for emo, cids in corpus.by_class.items():
        stride = max(1, len(cids) // max_per_class)
        for cid in cids[::stride][:max_per_class]:
            a0, a1 = int(corpus.offsets[int(cid)]), int(corpus.offsets[int(cid) + 1])
            items.append((np.asarray(corpus.audio[a0:a1], dtype=np.int16), emo))
    return items


def _speed_perturb_np(audio: NDArray[np.float32], rate: float, target_len: int) -> NDArray[np.float32]:
    if abs(rate - 1.0) < 0.01:
        return audio[:target_len]
    src_len = len(audio)
    out_idx = np.arange(target_len, dtype=np.float32) * rate
    out_idx = np.clip(out_idx, 0.0, max(0.0, float(src_len - 1)))
    lo = np.floor(out_idx).astype(np.int64)
    hi = np.minimum(lo + 1, src_len - 1)
    frac = out_idx - lo
    return (audio[lo] * (1.0 - frac) + audio[hi] * frac).astype(np.float32)


def _draw_meld_window(
    corpus: EmotionCorpus, emo: int, win_samples: int, rng: np.random.Generator
) -> NDArray[np.float32]:
    pool = corpus.by_class[emo]
    cid = int(pool[int(rng.integers(0, len(pool)))])
    a0, a1 = int(corpus.offsets[cid]), int(corpus.offsets[cid + 1])
    clip = np.asarray(corpus.audio[a0:a1], dtype=np.float32) / 32768.0
    if rng.random() < 0.30 and len(clip) >= SAMPLE_RATE:
        rate = float(rng.uniform(0.92, 1.10))
        clip = _speed_perturb_np(clip, rate, max(SAMPLE_RATE // 2, round(len(clip) / rate)))
    if len(clip) >= win_samples:
        start = int(rng.integers(0, len(clip) - win_samples + 1))
        return clip[start : start + win_samples]
    out = np.zeros(win_samples, dtype=np.float32)
    max_lead = max(1, min(SAMPLE_RATE, win_samples - len(clip)))
    lead = int(rng.integers(0, max_lead)) if rng.random() < 0.5 else 0
    out[lead : lead + len(clip)] = clip
    return out


def _draw_beat_window(
    corpus: EmotionCorpus, emo: int, win_samples: int, rng: np.random.Generator
) -> NDArray[np.float32]:
    pool = corpus.by_class[emo]
    cid = int(pool[int(rng.integers(0, len(pool)))])
    a0, a1 = int(corpus.offsets[cid]), int(corpus.offsets[cid + 1])
    span = a1 - a0
    extra = min(span, int(win_samples * 1.15))
    start = a0 + int(rng.integers(0, max(1, span - extra + 1)))
    seg = np.asarray(corpus.audio[start : start + extra], dtype=np.float32) / 32768.0
    if len(seg) < win_samples:
        out = np.zeros(win_samples, dtype=np.float32)
        out[: len(seg)] = seg
        return out
    if rng.random() < 0.35 and len(seg) >= int(win_samples * 1.13):
        rate = float(rng.uniform(0.90, 1.12))
        return _speed_perturb_np(seg, rate, win_samples)
    return seg[:win_samples]


def sample_batch(
    batch_size: int,
    beat_tr: EmotionCorpus,
    meld_tr: EmotionCorpus,
    rng: np.random.Generator,
    device: torch.device,
) -> EmotionBatch:
    win_samples = WINDOW_FRAMES * SAMPLES_PER_FRAME
    if batch_size <= 0:
        empty_audio = torch.zeros((0, win_samples), device=device, dtype=torch.float32)
        empty_labels = torch.zeros((0,), device=device, dtype=torch.long)
        return EmotionBatch(clean=empty_audio, noisy=empty_audio.clone(), labels=empty_labels)

    n_sil = min(batch_size, round(batch_size * 0.14) if batch_size < 4 else max(4, round(batch_size * 0.14)))
    n_beat = (batch_size - n_sil) // 2
    n_meld = batch_size - n_sil - n_beat

    audio_np = np.zeros((batch_size, win_samples), dtype=np.float32)
    labels_np = np.zeros(batch_size, dtype=np.int64)
    is_sil_np = np.zeros(batch_size, dtype=np.bool_)

    beat_probs = np.asarray(BEAT_CLASS_PROBS, dtype=np.float64)
    beat_probs /= beat_probs.sum()
    meld_probs = np.asarray(MELD_CLASS_PROBS, dtype=np.float64)
    meld_probs /= meld_probs.sum()

    for idx in range(n_beat):
        emo = int(rng.choice(EMOTION_COUNT, p=beat_probs))
        audio_np[idx] = _draw_beat_window(beat_tr, emo, win_samples, rng)
        labels_np[idx] = emo

    for offset in range(n_meld):
        row = n_beat + offset
        emo = int(rng.choice(MELD_CLASSES, p=meld_probs))
        audio_np[row] = _draw_meld_window(meld_tr, emo, win_samples, rng)
        labels_np[row] = emo

    for offset in range(n_sil):
        row = n_beat + n_meld + offset
        labels_np[row] = 0
        is_sil_np[row] = True

    clean = from_numpy(audio_np).to(device, non_blocking=True)
    labels = from_numpy(labels_np).to(device, non_blocking=True)
    is_sil = from_numpy(is_sil_np).to(device, non_blocking=True)

    rms = clean.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-5)
    target_db = torch.empty(batch_size, 1, device=device).uniform_(-34.0, -7.0)
    target_rms = 10.0 ** (target_db / 20.0)
    clean_scaled = torch.where(is_sil[:, None], torch.zeros_like(clean), clean * (target_rms / rms)).clamp(-1.0, 1.0)
    noisy = clean_scaled.clone()

    tilt = (torch.rand(batch_size, 1, device=device) - 0.5) * 0.7
    noisy = noisy + tilt * nn_func.pad(noisy[:, :-1], (1, 0))

    roll = torch.rand(batch_size, device=device)
    eq_idx = torch.nonzero((~is_sil) & (roll < 0.16), as_tuple=True)[0]
    if eq_idx.numel() > 0:
        noisy[eq_idx] = apply_mic_eq(noisy[eq_idx], device)
    rev_idx = torch.nonzero((~is_sil) & (roll >= 0.16) & (roll < 0.28), as_tuple=True)[0]
    if rev_idx.numel() > 0:
        noisy[rev_idx] = apply_room_reverb(noisy[rev_idx], device)

    noise_idx = torch.nonzero((~is_sil) & (torch.rand(batch_size, device=device) < 0.38), as_tuple=True)[0]
    if noise_idx.numel() > 0:
        n_c = int(noise_idx.numel())
        alpha = torch.empty(n_c, 1, device=device).uniform_(0.0, 2.0)
        snr_db = torch.empty(n_c, 1, device=device).uniform_(12.0, 42.0)
        bg = coloured_noise(n_c, win_samples, alpha, device)
        noisy[noise_idx] = noisy[noise_idx] + bg * target_rms[noise_idx] * (10.0 ** (-snr_db / 20.0))

    sil_idx = torch.nonzero(is_sil, as_tuple=True)[0]
    if sil_idx.numel() > 0:
        noisy[sil_idx] = silent_room_audio(int(sil_idx.numel()), win_samples, device)

    return EmotionBatch(clean=clean_scaled, noisy=noisy.clamp(-1.0, 1.0), labels=labels)


def frame_targets(clean_audio: Tensor, labels: Tensor, device: torch.device) -> FrameTargets:
    batch = int(clean_audio.shape[0])
    frame_rms = clean_audio.reshape(batch, WINDOW_FRAMES, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
    smooth_rms = nn_func.avg_pool1d(frame_rms[:, None, :], kernel_size=15, stride=1, padding=7)[:, 0, :]
    voiced = ((smooth_rms - 0.004) / 0.012).clamp(0.0, 1.0)
    energy_norm = (torch.log1p(smooth_rms * 40.0) / math.log(5.0)).clamp(0.0, 1.0)

    one_hot = nn_func.one_hot(labels, num_classes=EMOTION_COUNT).float()[:, None, :]
    smooth_oh = one_hot * 0.94 + 0.06 / EMOTION_COUNT
    neutral_oh = torch.zeros_like(smooth_oh)
    neutral_oh[:, :, 0] = 1.0
    probs_target = voiced[:, :, None] * smooth_oh + (1.0 - voiced[:, :, None]) * neutral_oh

    base_arousal = torch.tensor(EMOTION_BASE_AROUSAL, device=device, dtype=torch.float32)[labels][:, None]
    arousal_target = (voiced * (0.65 * base_arousal + 0.35 * energy_norm)).clamp(0.0, 1.0)
    return FrameTargets(probs=probs_target, arousal=arousal_target, voiced=voiced)
