from __future__ import annotations

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, cast

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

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
CREMAD_CLASSES = (0, 1, 2, 3, 6, 7)
CREMAD_CLASS_PROBS = (0.18, 0.17, 0.17, 0.17, 0.155, 0.155)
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


def cache_split_ready(cache_dir: Path, split: str) -> bool:
    return all((cache_dir / f"{split}_{name}.npy").exists() for name in ("audio", "offsets", "labels"))


def pick_available_class(
    classes: Sequence[int],
    weights: Sequence[float],
    by_class: Mapping[int, NDArray[np.int64]],
    rng: np.random.Generator,
) -> int | None:
    avail_c: list[int] = []
    avail_w: list[float] = []
    for cls, weight in zip(classes, weights, strict=True):
        pool = by_class.get(cls)
        if pool is not None and len(pool) > 0:
            avail_c.append(cls)
            avail_w.append(max(0.0, float(weight)))
    if not avail_c:
        avail_c = [cls for cls, pool in by_class.items() if 0 <= cls < EMOTION_COUNT and len(pool) > 0]
        if not avail_c:
            return None
        avail_w = [1.0] * len(avail_c)
    probs = np.asarray(avail_w, dtype=np.float64)
    total = float(probs.sum())
    probs = probs / total if total > 0.0 else np.full(len(avail_c), 1.0 / len(avail_c), dtype=np.float64)
    return int(rng.choice(avail_c, p=probs))


def _parse_beat_speakers(raw_meta: object, expected_count: int) -> list[str]:
    if isinstance(raw_meta, dict):
        meta = cast("dict[str, object]", raw_meta)
        raw_speakers = meta.get("speakers")
        if isinstance(raw_speakers, list):
            speakers_obj = cast("list[object]", raw_speakers)
            if len(speakers_obj) == expected_count and all(isinstance(spk, str) for spk in speakers_obj):
                return cast("list[str]", speakers_obj)
    raise ValueError("beat_train_meta.json must contain a speakers string list matching labels")


def load_beat_train_corpus(pseudo_dir: Path) -> BeatSplits:
    frame_offs = cast("NDArray[np.int64]", np.load(pseudo_dir / "beat_train_offsets.npy"))
    sample_offs = frame_offs * SAMPLES_PER_FRAME
    emotions = cast("NDArray[np.int64]", np.load(pseudo_dir / "beat_train_emotions.npy")).astype(np.int64)
    if len(sample_offs) != len(emotions) + 1:
        raise ValueError(f"BEAT offsets count {len(sample_offs)} != labels + 1 ({len(emotions) + 1})")
    raw_meta: object = json.loads((pseudo_dir / "beat_train_meta.json").read_text(encoding="utf-8"))
    speakers = _parse_beat_speakers(raw_meta, len(emotions))
    audio = cast("NDArray[np.int16]", np.load(pseudo_dir / "beat_train_audio.npy", mmap_mode="r"))
    dev_set = set(DEV_SPEAKERS)
    test_set = set(TEST_SPEAKERS)

    train_by: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    dev_by: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    min_samples = WINDOW_FRAMES * SAMPLES_PER_FRAME
    for cid, (spk, emo) in enumerate(zip(speakers, emotions, strict=True)):
        cls = int(emo)
        if not (0 <= cls < EMOTION_COUNT):
            continue
        if spk in test_set or int(sample_offs[cid + 1] - sample_offs[cid]) < min_samples:
            continue
        target = dev_by if spk in dev_set else train_by
        target[cls].append(cid)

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
    if len(offsets) != len(labels) + 1:
        raise ValueError(f"{split} offsets count {len(offsets)} != labels + 1 ({len(labels) + 1})")
    by_class: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    for cid, emo in enumerate(labels):
        cls = int(emo)
        if 0 <= cls < EMOTION_COUNT and int(offsets[cid + 1] - offsets[cid]) >= SAMPLE_RATE // 2:
            by_class[cls].append(cid)
    return EmotionCorpus(
        audio=audio,
        offsets=offsets,
        labels=labels,
        by_class={cls: np.asarray(vals, dtype=np.int64) for cls, vals in by_class.items() if vals},
    )


def load_cremad_corpus(cremad_cache: Path, split: str) -> EmotionCorpus:
    return load_meld_corpus(cremad_cache, split)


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


def speed_perturb(audio: NDArray[np.float32], rate: float, target_len: int) -> NDArray[np.float32]:
    if len(audio) == 0 or target_len <= 0:
        return np.zeros(0, dtype=np.float32)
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
        clip = speed_perturb(clip, rate, max(SAMPLE_RATE // 2, round(len(clip) / rate)))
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
        return speed_perturb(seg, rate, win_samples)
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

    n_sil = 0 if batch_size <= 1 else min(batch_size - 1, max(1, round(batch_size * 0.14)))
    has_beat = any(0 <= cls < EMOTION_COUNT and len(vals) > 0 for cls, vals in beat_tr.by_class.items())
    has_meld = any(0 <= cls < EMOTION_COUNT and len(vals) > 0 for cls, vals in meld_tr.by_class.items())
    n_voiced = batch_size - n_sil
    if has_beat and has_meld:
        n_beat = n_voiced // 2
        n_meld = n_voiced - n_beat
    elif has_beat:
        n_beat, n_meld = n_voiced, 0
    elif has_meld:
        n_beat, n_meld = 0, n_voiced
    else:
        n_beat, n_meld, n_sil = 0, 0, batch_size

    audio_np = np.zeros((batch_size, win_samples), dtype=np.float32)
    labels_np = np.zeros(batch_size, dtype=np.int64)
    is_sil_np = np.zeros(batch_size, dtype=np.bool_)

    beat_classes = tuple(range(EMOTION_COUNT))
    for idx in range(n_beat):
        emo = pick_available_class(beat_classes, BEAT_CLASS_PROBS, beat_tr.by_class, rng)
        if emo is None:
            is_sil_np[idx] = True
            continue
        audio_np[idx] = _draw_beat_window(beat_tr, emo, win_samples, rng)
        labels_np[idx] = emo

    for offset in range(n_meld):
        row = n_beat + offset
        emo = pick_available_class(MELD_CLASSES, MELD_CLASS_PROBS, meld_tr.by_class, rng)
        if emo is None:
            is_sil_np[row] = True
            continue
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
    smooth_rms = nn_func.avg_pool1d(frame_rms[:, None, :], kernel_size=11, stride=1, padding=5)[:, 0, :]
    clip_peak = smooth_rms.max(dim=1, keepdim=True).values.clamp_min(1e-4)
    rel_voiced = ((smooth_rms / clip_peak - 0.08) / 0.14).clamp(0.0, 1.0)
    abs_voiced = ((smooth_rms - 0.0015) / 0.0035).clamp(0.0, 1.0)
    voiced = rel_voiced * abs_voiced
    energy_norm = (torch.log1p(smooth_rms * 40.0) / math.log(5.0)).clamp(0.0, 1.0)

    one_hot = nn_func.one_hot(labels, num_classes=EMOTION_COUNT).float()[:, None, :]
    smooth_oh = one_hot * 0.94 + 0.06 / EMOTION_COUNT
    neutral_oh = torch.zeros_like(smooth_oh)
    neutral_oh[:, :, 0] = 1.0
    probs_target = voiced[:, :, None] * smooth_oh + (1.0 - voiced[:, :, None]) * neutral_oh

    base_arousal = torch.tensor(EMOTION_BASE_AROUSAL, device=device, dtype=torch.float32)[labels][:, None]
    arousal_target = (voiced * (0.65 * base_arousal + 0.35 * energy_norm)).clamp(0.0, 1.0)
    return FrameTargets(probs=probs_target, arousal=arousal_target, voiced=voiced)
