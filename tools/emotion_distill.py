from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from augment import apply_mic_eq, apply_room_reverb, coloured_noise, silent_room_audio
from clips import SAMPLE_RATE, SAMPLES_PER_FRAME
from emotion_data import (
    CREMAD_CLASSES,
    EMOTION_BASE_AROUSAL,
    EMOTION_COUNT,
    MELD_CLASSES,
    OUTPUT_COUNT,
    WINDOW_FRAMES,
    EmotionCorpus,
    cache_split_ready,
    load_cremad_corpus,
    load_meld_corpus,
    pick_available_class,
    speed_perturb,
)
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as nn_func
from torch_ops import from_numpy

TEACHER_FPS = 10
TEACHER_FRAMES = 50
CMN_RMS_THRESHOLD = 0.004
AGC_TARGET_RMS = 0.08
AGC_MIN_RMS = 0.002
AGC_TAU_SEC = 2.5
DISTILL_BEAT_PROBS = (0.18, 0.14, 0.11, 0.14, 0.14, 0.13, 0.08, 0.08)
DISTILL_CREMA_PROBS = (0.20, 0.20, 0.16, 0.20, 0.14, 0.10)
DISTILL_MELD_PROBS = (0.22, 0.20, 0.14, 0.14, 0.14, 0.08, 0.08)


@dataclass
class DistillSource:
    audio: NDArray[np.int16]
    audio_offsets: NDArray[np.int64]
    targets: NDArray[np.float16]
    target_offsets: NDArray[np.int64]
    labels: NDArray[np.int64]
    by_class: dict[int, NDArray[np.int64]]
    gt_blend: float


@dataclass(frozen=True)
class DistillCorpora:
    beat: DistillSource
    cremad: DistillSource
    meld: DistillSource
    libri_audio: NDArray[np.int16]
    libri_targets: NDArray[np.float16]


@dataclass(frozen=True)
class DistillBatch:
    clean: Tensor
    noisy: Tensor
    probs: Tensor
    arousal: Tensor
    voiced: Tensor
    cmn_mask: Tensor
    is_silent: Tensor


@dataclass(frozen=True)
class CompactAudio:
    audio: NDArray[np.int16]
    offsets: NDArray[np.int64]
    labels: NDArray[np.int64]


@dataclass(frozen=True)
class ClipSample:
    audio: NDArray[np.float32]
    target: NDArray[np.float32]


@dataclass(frozen=True)
class RawCpuBatch:
    audio: NDArray[np.float32]
    targets: NDArray[np.float32]
    is_silent: NDArray[np.bool_]
    n_voiced: int


def apply_streaming_agc(audio: NDArray[np.float32]) -> NDArray[np.float32]:
    clean = np.where(np.isfinite(audio), audio, np.float32(0.0)).astype(np.float32, copy=True)
    n_blocks = len(clean) // SAMPLES_PER_FRAME
    if n_blocks == 0:
        return clean
    out = clean[: n_blocks * SAMPLES_PER_FRAME]
    rms_ema = AGC_TARGET_RMS
    steady_alpha = 1.0 - math.exp(-0.02 / AGC_TAU_SEC)
    speech_blocks = 0
    for block_idx in range(n_blocks):
        start = block_idx * SAMPLES_PER_FRAME
        end = start + SAMPLES_PER_FRAME
        blk = np.clip(out[start:end], -16.0, 16.0)
        rms = min(1.0, float(np.sqrt(np.mean(np.square(blk, dtype=np.float64)))))
        if rms >= AGC_MIN_RMS:
            speech_blocks += 1
            alpha = max(steady_alpha, 1.0 / float(speech_blocks + 4))
            rms_ema = rms_ema + alpha * (rms - rms_ema)
        gain = min(12.0, max(0.25, AGC_TARGET_RMS / max(rms_ema, 0.004)))
        out[start:end] = np.clip(blk * gain, -1.0, 1.0)
    return out


def index_by_class(labels: NDArray[np.int64], offsets: NDArray[np.int64]) -> dict[int, NDArray[np.int64]]:
    if len(offsets) != len(labels) + 1:
        raise ValueError(f"audio offsets count {len(offsets)} != labels + 1 ({len(labels) + 1})")
    by_class: dict[int, list[int]] = {cls: [] for cls in range(EMOTION_COUNT)}
    for cid, emo in enumerate(labels):
        cls = int(emo)
        if 0 <= cls < EMOTION_COUNT and int(offsets[cid + 1] - offsets[cid]) >= SAMPLE_RATE // 2:
            by_class[cls].append(cid)
    return {cls: np.asarray(vals, dtype=np.int64) for cls, vals in by_class.items() if vals}


def load_aligned_source(
    audio: NDArray[np.int16],
    audio_offsets: NDArray[np.int64],
    labels: NDArray[np.int64],
    targets: NDArray[np.float16],
    target_offsets: NDArray[np.int64],
    gt_blend: float,
) -> DistillSource:
    if len(audio_offsets) != len(labels) + 1:
        raise ValueError(f"audio offsets count {len(audio_offsets)} != labels + 1 ({len(labels) + 1})")
    if len(audio_offsets) != len(target_offsets):
        raise ValueError(f"audio clip count {len(audio_offsets) - 1} != teacher count {len(target_offsets) - 1}")
    return DistillSource(
        audio=audio,
        audio_offsets=audio_offsets,
        targets=targets,
        target_offsets=target_offsets,
        labels=labels,
        by_class=index_by_class(labels, audio_offsets),
        gt_blend=gt_blend,
    )


def compact_corpus(corpus: EmotionCorpus) -> CompactAudio:
    cids = sorted(int(cid) for vals in corpus.by_class.values() for cid in vals)
    if not cids:
        return CompactAudio(
            np.zeros(0, dtype=np.int16),
            np.zeros(1, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
        )
    if len(cids) == len(corpus.labels) and cids == list(range(len(corpus.labels))):
        return CompactAudio(np.asarray(corpus.audio, dtype=np.int16), corpus.offsets, corpus.labels)
    pieces = [
        np.asarray(corpus.audio[int(corpus.offsets[cid]) : int(corpus.offsets[cid + 1])], dtype=np.int16)
        for cid in cids
    ]
    offs = np.zeros(len(cids) + 1, dtype=np.int64)
    for idx, piece in enumerate(pieces):
        offs[idx + 1] = offs[idx] + len(piece)
    return CompactAudio(
        np.concatenate(pieces), offs, np.asarray([int(corpus.labels[cid]) for cid in cids], dtype=np.int64)
    )


def distill_files_ready(teacher_dir: Path, feat_dir: Path, cremad_dir: Path, meld_dir: Path) -> bool:
    required = (
        teacher_dir / "beat_train_audio.npy",
        teacher_dir / "beat_train_audio_offs.npy",
        teacher_dir / "beat_train_labels.npy",
        teacher_dir / "beat_train_frame_targets.npy",
        teacher_dir / "crema_train_frame_targets.npy",
        teacher_dir / "meld_train_frame_targets.npy",
        teacher_dir / "libri_audio.npy",
        teacher_dir / "libri_frame_targets.npy",
        feat_dir / "beat_train_offs.npy",
        feat_dir / "crema_train_offs.npy",
        feat_dir / "meld_train_offs.npy",
    )
    return (
        all(path.exists() for path in required)
        and cache_split_ready(cremad_dir, "train")
        and cache_split_ready(meld_dir, "train")
    )


def load_distill_corpora(teacher_dir: Path, feat_dir: Path, cremad_cache: Path, meld_cache: Path) -> DistillCorpora:
    beat_audio = np.asarray(cast("NDArray[np.int16]", np.load(teacher_dir / "beat_train_audio.npy")), dtype=np.int16)
    beat_aoffs = cast("NDArray[np.int64]", np.load(teacher_dir / "beat_train_audio_offs.npy")).astype(np.int64)
    beat_lbls = cast("NDArray[np.int64]", np.load(teacher_dir / "beat_train_labels.npy")).astype(np.int64)
    beat_tgts = cast("NDArray[np.float16]", np.load(teacher_dir / "beat_train_frame_targets.npy"))
    beat_toffs = cast("NDArray[np.int64]", np.load(feat_dir / "beat_train_offs.npy")).astype(np.int64)
    beat_src = load_aligned_source(beat_audio, beat_aoffs, beat_lbls, beat_tgts, beat_toffs, gt_blend=0.35)

    crema = compact_corpus(load_cremad_corpus(cremad_cache, "train"))
    crema_tgts = cast("NDArray[np.float16]", np.load(teacher_dir / "crema_train_frame_targets.npy"))
    crema_toffs = cast("NDArray[np.int64]", np.load(feat_dir / "crema_train_offs.npy")).astype(np.int64)
    crema_src = load_aligned_source(crema.audio, crema.offsets, crema.labels, crema_tgts, crema_toffs, gt_blend=0.35)

    meld = compact_corpus(load_meld_corpus(meld_cache, "train"))
    meld_tgts = cast("NDArray[np.float16]", np.load(teacher_dir / "meld_train_frame_targets.npy"))
    meld_toffs = cast("NDArray[np.int64]", np.load(feat_dir / "meld_train_offs.npy")).astype(np.int64)
    meld_src = load_aligned_source(meld.audio, meld.offsets, meld.labels, meld_tgts, meld_toffs, gt_blend=0.75)

    libri_audio = np.asarray(cast("NDArray[np.int16]", np.load(teacher_dir / "libri_audio.npy")), dtype=np.int16)
    libri_targets = cast("NDArray[np.float16]", np.load(teacher_dir / "libri_frame_targets.npy"))
    if len(libri_audio) != len(libri_targets):
        raise ValueError(f"libri audio count {len(libri_audio)} != target count {len(libri_targets)}")
    return DistillCorpora(
        beat=beat_src,
        cremad=crema_src,
        meld=meld_src,
        libri_audio=libri_audio,
        libri_targets=libri_targets,
    )


def resample_targets(targets: NDArray[np.float32], target_len: int) -> NDArray[np.float32]:
    if target_len <= 0:
        return np.zeros((0, OUTPUT_COUNT), dtype=np.float32)
    if len(targets) == 0:
        neutral = np.zeros((target_len, OUTPUT_COUNT), dtype=np.float32)
        neutral[:, 0] = 1.0
        return neutral
    if len(targets) == target_len:
        return targets
    if len(targets) == 1:
        return np.repeat(targets[:1], target_len, axis=0)
    idx = np.linspace(0.0, float(len(targets) - 1), target_len, dtype=np.float32)
    lo = np.floor(idx).astype(np.int64)
    hi = np.minimum(lo + 1, len(targets) - 1)
    frac = (idx - lo)[:, None]
    return (targets[lo] * (1.0 - frac) + targets[hi] * frac).astype(np.float32)


def _place_with_pauses(
    clip: NDArray[np.float32],
    tgt: NDArray[np.float32],
    win_samples: int,
    rng: np.random.Generator,
) -> ClipSample:
    audio_out = np.zeros(win_samples, dtype=np.float32)
    tgt_out = np.zeros((TEACHER_FRAMES, OUTPUT_COUNT), dtype=np.float32)
    tgt_out[:, 0] = 1.0
    if len(clip) == 0:
        return ClipSample(audio_out, tgt_out)
    samp_per_tf = SAMPLE_RATE // TEACHER_FPS
    lead_frames = int(rng.integers(4, 15)) if rng.random() < 0.45 else 0
    lead_samp = lead_frames * samp_per_tf
    avail_samp = win_samples - lead_samp
    if len(clip) > avail_samp:
        s0 = int(rng.integers(0, len(clip) - avail_samp + 1))
        if len(tgt) > 0:
            f0 = round(s0 * len(tgt) / max(1, len(clip)))
            f1 = max(f0 + 1, round((s0 + avail_samp) * len(tgt) / max(1, len(clip))))
            tgt = tgt[min(f0, len(tgt) - 1) : min(f1, len(tgt))]
        clip = clip[s0 : s0 + avail_samp]
    put_samp = min(len(clip), avail_samp)
    put_frames = max(1, min(TEACHER_FRAMES - lead_frames, round(put_samp * TEACHER_FPS / SAMPLE_RATE)))
    audio_out[lead_samp : lead_samp + put_samp] = clip[:put_samp]
    tgt_out[lead_frames : lead_frames + put_frames] = resample_targets(tgt, put_frames)
    if rng.random() < 0.15 and put_frames >= 24:
        p_len = int(rng.integers(3, 8))
        p_start = lead_frames + int(rng.integers(6, put_frames - p_len - 4))
        sp0 = p_start * samp_per_tf
        sp1 = (p_start + p_len) * samp_per_tf
        audio_out[sp0:sp1] = 0.0
        tgt_out[p_start : p_start + p_len] = 0.0
        tgt_out[p_start : p_start + p_len, 0] = 1.0
    return ClipSample(audio_out, tgt_out)


def draw_distill_item(src: DistillSource, emo: int, win_samples: int, rng: np.random.Generator) -> ClipSample:
    pool = src.by_class[emo]
    cid = int(pool[int(rng.integers(0, len(pool)))])
    a0, a1 = int(src.audio_offsets[cid]), int(src.audio_offsets[cid + 1])
    t0, t1 = int(src.target_offsets[cid]), int(src.target_offsets[cid + 1])
    clip = np.asarray(src.audio[a0:a1], dtype=np.float32) / 32768.0
    tgt = np.asarray(src.targets[t0:t1], dtype=np.float32)
    if len(tgt) == 0:
        tgt = np.zeros((1, OUTPUT_COUNT), dtype=np.float32)
        tgt[:, 0] = 1.0
    max_clip_samp = len(tgt) * (SAMPLE_RATE // TEACHER_FPS)
    if max_clip_samp > 0 and len(clip) > max_clip_samp and t1 > t0:
        clip = clip[:max_clip_samp]
    if src.gt_blend > 0.0:
        gt_p = np.full(EMOTION_COUNT, 0.04 / EMOTION_COUNT, dtype=np.float32)
        gt_p[emo] += 0.96
        gt_a = float(EMOTION_BASE_AROUSAL[emo])
        tgt = tgt.copy()
        tgt[:, :EMOTION_COUNT] = src.gt_blend * gt_p[None, :] + (1.0 - src.gt_blend) * tgt[:, :EMOTION_COUNT]
        tgt[:, EMOTION_COUNT] = src.gt_blend * gt_a + (1.0 - src.gt_blend) * tgt[:, EMOTION_COUNT]
    if rng.random() < 0.25 and len(clip) >= SAMPLE_RATE:
        rate = float(rng.uniform(0.92, 1.10))
        new_len = max(SAMPLE_RATE // 2, round(len(clip) / rate))
        clip = speed_perturb(clip, rate, new_len)
        tgt = resample_targets(tgt, max(1, round(new_len * TEACHER_FPS / SAMPLE_RATE)))
    return _place_with_pauses(clip, tgt, win_samples, rng)


def _harmonic_music_bed(size: int, count: int, device: torch.device) -> Tensor:
    times = torch.arange(count, device=device, dtype=torch.float32)[None, :] / SAMPLE_RATE
    roots = torch.empty(size, 1, device=device).uniform_(110.0, 330.0)
    ratios = torch.tensor([1.0, 1.25, 1.5, 2.0], device=device, dtype=torch.float32)[None, :, None]
    phases = torch.rand(size, 4, 1, device=device) * (2.0 * math.pi)
    freqs = roots[:, :, None] * ratios
    waves = torch.sin(2.0 * math.pi * freqs * times[:, None, :] + phases).mean(dim=1)
    mod_hz = torch.empty(size, 1, device=device).uniform_(0.3, 1.8)
    env = 0.55 + 0.45 * torch.sin(2.0 * math.pi * mod_hz * times)
    bed = waves * env
    rms = bed.square().mean(dim=1, keepdim=True).sqrt().clamp_min(1e-6)
    return bed / rms


def _augment_distill_audio(
    clean_scaled: Tensor,
    target_rms: Tensor,
    n_voiced: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tensor:
    batch_size, win_samples = clean_scaled.shape
    noisy = clean_scaled.clone()
    tilt_rows = np.flatnonzero(rng.random(n_voiced) < 0.35)
    if len(tilt_rows) > 0:
        tilt_idx = torch.as_tensor(tilt_rows, dtype=torch.long, device=device)
        tilt = torch.empty(len(tilt_rows), 1, device=device).uniform_(-0.08, 0.08)
        noisy[tilt_idx] = noisy[tilt_idx] + tilt * nn_func.pad(noisy[tilt_idx, :-1], (1, 0))

    roll = rng.random(n_voiced)
    eq_rows = np.flatnonzero(roll < 0.14)
    if len(eq_rows) > 0:
        eq_idx = torch.as_tensor(eq_rows, dtype=torch.long, device=device)
        noisy[eq_idx] = apply_mic_eq(noisy[eq_idx], device)
    rev_rows = np.flatnonzero((roll >= 0.14) & (roll < 0.28))
    if len(rev_rows) > 0:
        rev_idx = torch.as_tensor(rev_rows, dtype=torch.long, device=device)
        noisy[rev_idx] = apply_room_reverb(noisy[rev_idx], device)
    mus_rows = np.flatnonzero(rng.random(n_voiced) < 0.12)
    if len(mus_rows) > 0:
        mus_idx = torch.as_tensor(mus_rows, dtype=torch.long, device=device)
        bed = _harmonic_music_bed(len(mus_rows), win_samples, device)
        mus_snr = torch.empty(len(mus_rows), 1, device=device).uniform_(15.0, 24.0)
        noisy[mus_idx] = noisy[mus_idx] + bed * target_rms[mus_idx] * (10.0 ** (-mus_snr / 20.0))
    noise_rows = np.flatnonzero(rng.random(n_voiced) < 0.26)
    if len(noise_rows) > 0:
        noise_idx = torch.as_tensor(noise_rows, dtype=torch.long, device=device)
        alpha = torch.empty(len(noise_rows), 1, device=device).uniform_(0.0, 2.0)
        snr_db = torch.empty(len(noise_rows), 1, device=device).uniform_(18.0, 42.0)
        bg = coloured_noise(len(noise_rows), win_samples, alpha, device)
        noisy[noise_idx] = noisy[noise_idx] + bg * target_rms[noise_idx] * (10.0 ** (-snr_db / 20.0))
    n_sil = batch_size - n_voiced
    if n_sil > 0:
        noisy[n_voiced:] = silent_room_audio(n_sil, win_samples, device) * 0.40
    return noisy.clamp(-1.0, 1.0)


def _has_source_clips(src: DistillSource) -> bool:
    return any(0 <= cls < EMOTION_COUNT and len(vals) > 0 for cls, vals in src.by_class.items())


def sample_distill_cpu(
    batch_size: int,
    corpora: DistillCorpora,
    rng: np.random.Generator,
) -> RawCpuBatch:
    win_samples = WINDOW_FRAMES * SAMPLES_PER_FRAME
    if batch_size <= 0:
        return RawCpuBatch(
            audio=np.zeros((0, win_samples), dtype=np.float32),
            targets=np.zeros((0, TEACHER_FRAMES, OUTPUT_COUNT), dtype=np.float32),
            is_silent=np.zeros(0, dtype=np.bool_),
            n_voiced=0,
        )
    n_sil = 0 if batch_size == 1 else min(batch_size - 1, max(1, round(batch_size * 0.12)))
    n_voiced = batch_size - n_sil
    has_beat = _has_source_clips(corpora.beat)
    has_crema = _has_source_clips(corpora.cremad)
    has_meld = _has_source_clips(corpora.meld)
    n_lib_pool = min(len(corpora.libri_audio), len(corpora.libri_targets))
    has_libri = n_lib_pool > 0

    n_libri = min(n_voiced, round(batch_size * 0.10)) if has_libri else 0
    n_beat = min(n_voiced - n_libri, round(batch_size * 0.28)) if has_beat else 0
    n_crema = min(n_voiced - n_libri - n_beat, round(batch_size * 0.34)) if has_crema else 0
    n_meld = max(0, n_voiced - n_libri - n_beat - n_crema) if has_meld else 0
    leftover = n_voiced - (n_libri + n_beat + n_crema + n_meld)
    if leftover > 0:
        if has_beat:
            n_beat += leftover
        elif has_crema:
            n_crema += leftover
        elif has_meld:
            n_meld += leftover
        elif has_libri:
            n_libri += leftover
        else:
            n_voiced = 0

    audio_np = np.zeros((batch_size, win_samples), dtype=np.float32)
    tgt_np = np.zeros((batch_size, TEACHER_FRAMES, OUTPUT_COUNT), dtype=np.float32)
    tgt_np[:, :, 0] = 1.0
    is_sil_np = np.zeros(batch_size, dtype=np.bool_)

    beat_classes = tuple(range(EMOTION_COUNT))
    row = 0
    for _ in range(n_beat):
        emo = pick_available_class(beat_classes, DISTILL_BEAT_PROBS, corpora.beat.by_class, rng)
        if emo is not None:
            sample = draw_distill_item(corpora.beat, emo, win_samples, rng)
            audio_np[row], tgt_np[row] = sample.audio, sample.target
            row += 1
    for _ in range(n_crema):
        emo = pick_available_class(CREMAD_CLASSES, DISTILL_CREMA_PROBS, corpora.cremad.by_class, rng)
        if emo is not None:
            sample = draw_distill_item(corpora.cremad, emo, win_samples, rng)
            audio_np[row], tgt_np[row] = sample.audio, sample.target
            row += 1
    for _ in range(n_meld):
        emo = pick_available_class(MELD_CLASSES, DISTILL_MELD_PROBS, corpora.meld.by_class, rng)
        if emo is not None:
            sample = draw_distill_item(corpora.meld, emo, win_samples, rng)
            audio_np[row], tgt_np[row] = sample.audio, sample.target
            row += 1
    for _ in range(n_libri):
        cid = int(rng.integers(0, n_lib_pool))
        clip = np.asarray(corpora.libri_audio[cid], dtype=np.float32) / 32768.0
        tgt = np.asarray(corpora.libri_targets[cid], dtype=np.float32)
        sample = _place_with_pauses(clip, tgt, win_samples, rng)
        audio_np[row], tgt_np[row] = sample.audio, sample.target
        row += 1
    is_sil_np[row:] = True
    return RawCpuBatch(audio=audio_np, targets=tgt_np, is_silent=is_sil_np, n_voiced=row)


def finalize_distill_batch(
    raw: RawCpuBatch,
    rng: np.random.Generator,
    device: torch.device,
) -> DistillBatch:
    batch_size = len(raw.audio)
    if batch_size == 0:
        win_samples = WINDOW_FRAMES * SAMPLES_PER_FRAME
        empty_audio = torch.zeros((0, win_samples), device=device, dtype=torch.float32)
        return DistillBatch(
            clean=empty_audio,
            noisy=empty_audio.clone(),
            probs=torch.zeros((0, WINDOW_FRAMES, EMOTION_COUNT), device=device, dtype=torch.float32),
            arousal=torch.zeros((0, WINDOW_FRAMES), device=device, dtype=torch.float32),
            voiced=torch.zeros((0, WINDOW_FRAMES), device=device, dtype=torch.float32),
            cmn_mask=torch.zeros((0, WINDOW_FRAMES * 2), device=device, dtype=torch.float32),
            is_silent=torch.zeros((0,), device=device, dtype=torch.bool),
        )
    clean = torch.nan_to_num(from_numpy(raw.audio).to(device, non_blocking=True), nan=0.0, posinf=0.0, neginf=0.0)
    tgt10_raw = from_numpy(raw.targets).to(device, non_blocking=True)
    raw_p10 = torch.nan_to_num(tgt10_raw[:, :, :EMOTION_COUNT], nan=0.0, posinf=0.0, neginf=0.0).clamp_min(0.0)
    neut10 = torch.zeros_like(raw_p10)
    neut10[:, :, 0] = 1.0
    raw_p10 = torch.where(raw_p10.sum(dim=-1, keepdim=True) <= 1e-6, neut10, raw_p10)
    raw_a10 = torch.nan_to_num(
        tgt10_raw[:, :, EMOTION_COUNT : EMOTION_COUNT + 1], nan=0.0, posinf=1.0, neginf=0.0
    ).clamp(0.0, 1.0)
    tgt10 = torch.cat([raw_p10, raw_a10], dim=-1)
    is_sil = from_numpy(raw.is_silent).to(device, non_blocking=True)

    active_sq = clean.square()
    nz_mask = (active_sq > 1e-8).float()
    voiced_rms = (
        (active_sq.sum(dim=1, keepdim=True) / nz_mask.sum(dim=1, keepdim=True).clamp_min(1.0)).sqrt().clamp_min(1e-5)
    )
    target_db = torch.empty(batch_size, 1, device=device).uniform_(-26.0, -12.0)
    target_rms = 10.0 ** (target_db / 20.0)
    clean_scaled = torch.where(is_sil[:, None], torch.zeros_like(clean), clean * (target_rms / voiced_rms)).clamp(
        -1.0, 1.0
    )
    n_voiced = max(0, min(batch_size, raw.n_voiced))
    noisy = _augment_distill_audio(clean_scaled, target_rms, n_voiced, rng, device)

    frms = clean_scaled.reshape(batch_size, WINDOW_FRAMES, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
    srms = nn_func.avg_pool1d(frms[:, None, :], kernel_size=11, stride=1, padding=5)[:, 0, :]
    clip_peak = srms.max(dim=1, keepdim=True).values.clamp_min(1e-4)
    rel_v = ((srms / clip_peak - 0.08) / 0.14).clamp(0.0, 1.0)
    abs_v = ((srms - 0.002) / 0.004).clamp(0.0, 1.0)
    voiced = torch.where(is_sil[:, None], torch.zeros_like(rel_v), rel_v * abs_v)

    noisy_frms = noisy.reshape(batch_size, WINDOW_FRAMES, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
    sil_leak = (torch.rand((batch_size, 1), device=device) < 0.50) & is_sil[:, None]
    voiced_cmn = (noisy_frms >= CMN_RMS_THRESHOLD) & ((frms >= 0.003) | (voiced >= 0.10)) & (~is_sil[:, None])
    sil_cmn = sil_leak & (noisy_frms >= CMN_RMS_THRESHOLD)
    cmn_mask = (voiced_cmn | sil_cmn).float().repeat_interleave(2, dim=1)

    tgt50 = nn_func.interpolate(
        tgt10.transpose(1, 2), size=WINDOW_FRAMES, mode="linear", align_corners=False
    ).transpose(1, 2)
    raw_p = tgt50[:, :, :EMOTION_COUNT].clamp_min(1e-5)
    raw_p = raw_p / raw_p.sum(dim=-1, keepdim=True)
    neutral_oh = torch.zeros_like(raw_p)
    neutral_oh[:, :, 0] = 1.0
    probs = voiced[:, :, None] * raw_p + (1.0 - voiced[:, :, None]) * neutral_oh
    arousal = (voiced * tgt50[:, :, EMOTION_COUNT].clamp(0.0, 1.0)).clamp(0.0, 1.0)
    return DistillBatch(
        clean=clean_scaled,
        noisy=noisy,
        probs=probs,
        arousal=arousal,
        voiced=voiced,
        cmn_mask=cmn_mask,
        is_silent=is_sil,
    )


def sample_distill_batch(
    batch_size: int,
    corpora: DistillCorpora,
    rng: np.random.Generator,
    device: torch.device,
) -> DistillBatch:
    return finalize_distill_batch(sample_distill_cpu(batch_size, corpora, rng), rng, device)
