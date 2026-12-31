from __future__ import annotations

import argparse
import math
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from augment import silent_room_audio
from clips import SAMPLE_RATE, SAMPLES_PER_FRAME
from emotion_data import (
    CREMAD_CLASSES,
    EMOTION_CHANNELS,
    EMOTION_COUNT,
    MELD_CLASSES,
    OUTPUT_COUNT,
    WINDOW_FRAMES,
    EmotionCorpus,
    cache_split_ready,
    corpus_to_eval_items,
    load_beat_test_clips,
    load_beat_train_corpus,
    load_cremad_corpus,
    load_meld_corpus,
    sample_batch,
)
from emotion_data import (
    frame_targets as _frame_targets,
)
from emotion_distill import (
    CMN_RMS_THRESHOLD,
    DistillCorpora,
    RawCpuBatch,
    apply_streaming_agc,
    distill_files_ready,
    finalize_distill_batch,
    load_distill_corpora,
    sample_distill_batch,
    sample_distill_cpu,
)
from export import ExportInfo, write_ensemble, write_ensemble_reference, write_model, write_reference
from model import MEL_BANDS, ModelShape, SpeechFace
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as nn_func
from torch_ops import autocast_bf16, backward, configure_cuda, from_numpy, seed_all, step_optimiser

WARMUP_FRAMES = 25
CARRY_WARMUP_FRAMES = 65
STATE_CARRY_PROB = 0.25
PREWARM_EMA_PROB = 0.60
EMA_DECAY = 0.997


@dataclass(frozen=True)
class FeatureStats:
    mean: Tensor
    scale: Tensor


@dataclass(frozen=True)
class EvalResult:
    macro_f1: float
    balanced_acc: float
    weighted_acc: float
    neutral_fp: float
    per_class_f1: dict[str, float]


@dataclass(frozen=True)
class EvalSuite:
    beat_dev: list[tuple[NDArray[np.int16], int]]
    cremad_dev: list[tuple[NDArray[np.int16], int]]
    meld_dev: list[tuple[NDArray[np.int16], int]]


@dataclass(frozen=True)
class TrainData:
    beat_tr: EmotionCorpus
    meld_tr: EmotionCorpus
    distill: DistillCorpora | None


@dataclass(frozen=True)
class GatedInference:
    logits: Tensor
    frame_rms: Tensor


@dataclass(frozen=True)
class StepOutput:
    loss: Tensor
    next_state: Tensor


def _estimate_stats(data: TrainData, device: torch.device) -> FeatureStats:
    rng = np.random.default_rng(7)
    feats_mod = SpeechFace(ModelShape(hidden=64, layers=1, outputs=OUTPUT_COUNT)).features.to(device)
    acc_sum = torch.zeros(MEL_BANDS, device=device, dtype=torch.float64)
    acc_sq = torch.zeros(MEL_BANDS, device=device, dtype=torch.float64)
    count = 0.0
    with torch.no_grad():
        for _ in range(28):
            if data.distill is not None:
                batch = sample_distill_batch(64, data.distill, rng, device)
                noisy = batch.noisy
                mask = batch.cmn_mask
            else:
                raw_b = sample_batch(64, data.beat_tr, data.meld_tr, rng, device)
                noisy = raw_b.noisy
                frms = noisy.reshape(noisy.shape[0], WINDOW_FRAMES, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
                mask = (frms >= CMN_RMS_THRESHOLD).float().repeat_interleave(2, dim=1)
            mel = feats_mod(noisy).double()
            weights = mask[:, : mel.shape[1]].double().unsqueeze(-1)
            safe_mel = torch.where(weights > 0.0, mel, torch.zeros_like(mel))
            acc_sum += (safe_mel * weights).sum(dim=(0, 1))
            acc_sq += (safe_mel.square() * weights).sum(dim=(0, 1))
            count += float(weights.sum().item())
    mean = (acc_sum / max(1.0, count)).float()
    var = (acc_sq / max(1.0, count) - mean.double().square()).clamp_min(1e-4)
    return FeatureStats(mean=mean, scale=(1.0 / var.sqrt()).float())


def infer_gated_batch(models: list[SpeechFace], audio: Tensor) -> GatedInference:
    if not models:
        raise ValueError("models must not be empty")
    batch_size = int(audio.shape[0])
    n_blocks = int(audio.shape[1]) // SAMPLES_PER_FRAME
    if batch_size == 0 or n_blocks == 0:
        return GatedInference(
            logits=torch.zeros((batch_size, 0, OUTPUT_COUNT), device=audio.device, dtype=torch.float32),
            frame_rms=torch.zeros((batch_size, n_blocks), device=audio.device, dtype=torch.float32),
        )
    trimmed = torch.nan_to_num(audio[:, : n_blocks * SAMPLES_PER_FRAME], nan=0.0, posinf=0.0, neginf=0.0).clamp(
        -16.0, 16.0
    )
    frame_rms = trimmed.reshape(batch_size, n_blocks, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
    cmn_mask = (frame_rms >= CMN_RMS_THRESHOLD).float().repeat_interleave(2, dim=1)
    logits_sum: Tensor | None = None
    for member in models:
        mel = member.features(trimmed)
        use_mask = cmn_mask[:, : mel.shape[1]]
        encoded = member.from_mel_hidden_stateful(mel, cmn_mask=use_mask)
        out = member.decode(encoded.hidden).float()
        logits_sum = out if logits_sum is None else logits_sum + out
    assert logits_sum is not None
    return GatedInference(logits=logits_sum / float(len(models)), frame_rms=frame_rms)


def metrics_from_cm(cm: NDArray[np.int64], valid_classes: tuple[int, ...]) -> EvalResult:
    f1s: dict[str, float] = {}
    recalls: list[float] = []
    for cls in valid_classes:
        tp = float(cm[cls, cls])
        fp = float(cm[:, cls].sum() - tp)
        fn = float(cm[cls, :].sum() - tp)
        prec = tp / max(1.0, tp + fp)
        rec = tp / max(1.0, tp + fn)
        f1s[EMOTION_CHANNELS[cls]] = 2.0 * prec * rec / max(1e-6, prec + rec)
        recalls.append(rec)
    total = float(cm.sum())
    correct = float(np.trace(cm))
    neutral_total = float(cm[0, :].sum())
    neutral_fp = float(neutral_total - cm[0, 0]) / max(1.0, neutral_total)
    return EvalResult(
        macro_f1=float(np.mean(list(f1s.values()))) if f1s else 0.0,
        balanced_acc=float(np.mean(recalls)) if recalls else 0.0,
        weighted_acc=correct / max(1.0, total),
        neutral_fp=neutral_fp,
        per_class_f1=f1s,
    )


@torch.no_grad()
def _evaluate_clips(
    models: list[SpeechFace],
    items: list[tuple[NDArray[np.int16], int]],
    device: torch.device,
    valid_classes: tuple[int, ...],
    lead_silence_sec: float = 0.0,
    max_speech_sec: float = 20.0,
) -> EvalResult:
    cm = np.zeros((EMOTION_COUNT, EMOTION_COUNT), dtype=np.int64)
    lead_samples = round(lead_silence_sec * SAMPLE_RATE)
    lead_blocks = lead_samples // SAMPLES_PER_FRAME
    max_samples = round(max_speech_sec * SAMPLE_RATE)
    rng = np.random.default_rng(123)

    prepared: list[tuple[NDArray[np.float32], int]] = []
    for audio_i16, true_lbl in items:
        if true_lbl not in valid_classes:
            continue
        seg = np.asarray(audio_i16[:max_samples], dtype=np.float32) / 32768.0
        if len(seg) < SAMPLE_RATE // 2:
            continue
        if lead_samples > 0:
            quiet = rng.normal(0.0, 1e-4, size=lead_samples).astype(np.float32)
            seg = np.concatenate([quiet, seg])
        prepared.append((apply_streaming_agc(seg), true_lbl))

    order = sorted(range(len(prepared)), key=lambda idx: len(prepared[idx][0]))
    batch_size = 64
    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        max_len = max(len(prepared[item_idx][0]) for item_idx in idxs)
        n_blocks = max_len // SAMPLES_PER_FRAME
        padded = np.zeros((len(idxs), n_blocks * SAMPLES_PER_FRAME), dtype=np.float32)
        valid_blocks: list[int] = []
        for bi, orig_i in enumerate(idxs):
            seg = prepared[orig_i][0]
            take = min(len(seg), padded.shape[1])
            padded[bi, :take] = seg[:take]
            valid_blocks.append(take // SAMPLES_PER_FRAME)
        au = from_numpy(padded).to(device)
        inferred = infer_gated_batch(models, au)
        probs_all = torch.softmax(inferred.logits[:, :, :EMOTION_COUNT], dim=-1).cpu().numpy()
        rms_all = inferred.frame_rms.cpu().numpy()
        for bi, orig_i in enumerate(idxs):
            true_lbl = prepared[orig_i][1]
            v_end = min(valid_blocks[bi], probs_all.shape[1])
            if v_end <= lead_blocks:
                continue
            probs = probs_all[bi, lead_blocks:v_end]
            rms_tail = rms_all[bi, lead_blocks:v_end]
            peak_rms = float(rms_tail.max()) if len(rms_tail) > 0 else 0.0
            active = (rms_tail >= CMN_RMS_THRESHOLD) & (rms_tail >= peak_rms * 0.15)
            if int(active.sum()) >= 8:
                mean_p = probs[active].mean(axis=0)
            else:
                warm = min(WARMUP_FRAMES, max(0, len(probs) - 1))
                mean_p = probs[warm:].mean(axis=0)
            allowed = np.asarray([mean_p[cls] for cls in valid_classes], dtype=np.float32)
            pred_lbl = valid_classes[int(np.argmax(allowed))]
            cm[true_lbl, pred_lbl] += 1
    return metrics_from_cm(cm, valid_classes)


def _spec_augment_mel(mel: Tensor) -> Tensor:
    batch, frames, bands = mel.shape
    out = mel.clone()
    f_w = int(torch.randint(1, 4, (1,)).item())
    f_0 = int(torch.randint(0, max(1, bands - f_w), (1,)).item())
    mask = (torch.rand((batch, 1, 1), device=mel.device) < 0.25).to(out.dtype)
    fill = out.mean(dim=(1, 2), keepdim=True)
    out[:, :, f_0 : f_0 + f_w] = out[:, :, f_0 : f_0 + f_w] * (1.0 - mask) + fill * mask
    t_w = int(torch.randint(4, 13, (1,)).item())
    t_0 = int(torch.randint(0, max(1, frames - t_w), (1,)).item())
    t_mask = (torch.rand((batch, 1, 1), device=mel.device) < 0.20).to(out.dtype)
    out[:, t_0 : t_0 + t_w, :] = out[:, t_0 : t_0 + t_w, :] * (1.0 - t_mask) + fill * t_mask
    return out


def sample_prewarm_ema(model: SpeechFace, raw_mel: Tensor, cmn_mask: Tensor, is_silent: Tensor) -> Tensor:
    with torch.no_grad():
        norm = (raw_mel - model.get_buffer("mean")) * model.get_buffer("scale")
        weights = (
            torch.nan_to_num(cmn_mask, nan=0.0, posinf=1.0, neginf=0.0).clamp(0.0, 1.0).unsqueeze(-1).to(norm.dtype)
        )
        safe_norm = torch.where(weights > 0.0, norm, torch.zeros_like(norm))
        denom = weights.sum(dim=1).clamp_min(1.0)
        clip_mean = (safe_norm * weights).sum(dim=1) / denom
        voiced_idx = torch.nonzero(~is_silent, as_tuple=True)[0]
        if voiced_idx.numel() > 0:
            picks = torch.randint(0, int(voiced_idx.numel()), (raw_mel.shape[0],), device=raw_mel.device)
            donor = clip_mean[voiced_idx[picks]]
        else:
            donor = torch.zeros_like(clip_mean)
        base_ema = torch.where(is_silent[:, None], donor, clip_mean)
        jitter = torch.randn_like(base_ema) * 0.15
        use_warm = (torch.rand((raw_mel.shape[0], 1), device=raw_mel.device) < PREWARM_EMA_PROB).to(norm.dtype)
        return (base_ema + jitter) * use_warm


def step_loss(
    model: SpeechFace,
    data: TrainData,
    init_state: Tensor | None,
    trim: int,
    rng: np.random.Generator,
    device: torch.device,
    prefetched: RawCpuBatch | None = None,
) -> StepOutput:
    if data.distill is not None:
        batch = (
            finalize_distill_batch(prefetched, rng, device)
            if prefetched is not None
            else sample_distill_batch(64, data.distill, rng, device)
        )
        noisy = batch.noisy
        p_tgt = batch.probs[:, trim:, :]
        a_tgt = batch.arousal[:, trim:]
        voiced = batch.voiced[:, trim:]
        cmn_mask = batch.cmn_mask
        is_silent = batch.is_silent
        soft_targets = True
    else:
        raw_batch = sample_batch(64, data.beat_tr, data.meld_tr, rng, device)
        targets = _frame_targets(raw_batch.clean, raw_batch.labels, device)
        noisy = raw_batch.noisy
        p_tgt = targets.probs[:, trim:, :]
        a_tgt = targets.arousal[:, trim:]
        voiced = targets.voiced[:, trim:]
        frms = noisy.reshape(noisy.shape[0], WINDOW_FRAMES, SAMPLES_PER_FRAME).square().mean(dim=-1).sqrt()
        cmn_mask = (frms >= CMN_RMS_THRESHOLD).float().repeat_interleave(2, dim=1)
        is_silent = raw_batch.clean.square().mean(dim=1) < 1e-10
        soft_targets = False

    if noisy.shape[0] == 0:
        empty_state = (
            init_state
            if init_state is not None
            else torch.zeros((model.shape.layers, 0, model.shape.hidden), device=device, dtype=torch.float32)
        )
        return StepOutput(loss=next(model.parameters()).sum() * 0.0, next_state=empty_state)

    with autocast_bf16(device, device.type == "cuda"):
        raw_mel = model.features(noisy)
        init_ema = sample_prewarm_ema(model, raw_mel, cmn_mask[:, : raw_mel.shape[1]], is_silent)
        mel = _spec_augment_mel(raw_mel)
        encoded = model.from_mel_hidden_stateful(
            mel, init_state, cmn_mask=cmn_mask[:, : mel.shape[1]], init_ema=init_ema
        )
        raw_out = model.decode(model.output_drop(encoded.hidden))
        emo_logits = raw_out[:, trim:, :EMOTION_COUNT].float()
        arousal_pred = torch.sigmoid(raw_out[:, trim:, EMOTION_COUNT].float())
        log_probs = nn_func.log_softmax(emo_logits, dim=-1)
        probs_pred = torch.softmax(emo_logits, dim=-1)
        ce = -(p_tgt * log_probs).sum(dim=-1)
        if not soft_targets:
            pt = (p_tgt * probs_pred).sum(dim=-1).clamp(1e-4, 1.0)
            ce = ce * (0.40 + 0.60 * (1.0 - pt).pow(1.25))
        v_w = 0.05 + 0.95 * voiced
        loss_emo = (ce * v_w).sum() / v_w.sum().clamp_min(1.0)
        loss_arousal = nn_func.smooth_l1_loss(arousal_pred, a_tgt)
        sil_mask = (voiced < 0.05).float()
        sil_pen = (
            ((1.0 - probs_pred[:, :, 0]).square() + arousal_pred.square()) * sil_mask
        ).sum() / sil_mask.sum().clamp_min(1.0)
        loss = loss_emo + 0.45 * loss_arousal + 0.85 * sil_pen
    return StepOutput(loss=loss, next_state=encoded.state)


def train_member(
    seed: int,
    hidden: int,
    conv_kernel: int,
    cmn_alpha: float,
    steps: int,
    lr: float,
    data: TrainData,
    eval_suite: EvalSuite,
    stats: FeatureStats,
    device: torch.device,
) -> SpeechFace:
    seed_all(seed)
    shape = ModelShape(
        hidden=hidden, layers=2, outputs=OUTPUT_COUNT, conv_kernel=conv_kernel, cmn_alpha=cmn_alpha, use_delta=True
    )
    model = SpeechFace(shape, dropout=0.15, input_dropout=0.03).to(device)
    with torch.no_grad():
        _ = model.get_buffer("mean").copy_(stats.mean)
        _ = model.get_buffer("scale").copy_(stats.scale)
    ema_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
    best_score = -1.0
    best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    warmup_steps = min(400, max(100, steps // 20))
    sched = torch.optim.lr_scheduler.LambdaLR(
        optim,
        lr_lambda=lambda step_idx: (
            (step_idx + 1) / warmup_steps
            if step_idx < warmup_steps
            else 0.04
            + 0.96 * 0.5 * (1.0 + math.cos(math.pi * (step_idx - warmup_steps) / max(1, steps - warmup_steps)))
        ),
    )
    rng = np.random.default_rng(seed + 17)
    cpu_rng = np.random.default_rng(seed + 997)
    carry_state: Tensor | None = None
    ema_start = int(steps * 0.35)
    carry_start = int(steps * 0.20)
    t0 = time.monotonic()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: Future[RawCpuBatch] | None = (
            pool.submit(sample_distill_cpu, 64, data.distill, cpu_rng) if data.distill is not None else None
        )
        for step in range(1, steps + 1):
            _ = model.train(True)
            prefetched: RawCpuBatch | None = None
            if pending is not None and data.distill is not None:
                prefetched = pending.result()
                pending = pool.submit(sample_distill_cpu, 64, data.distill, cpu_rng) if step < steps else None
            init_state: Tensor | None = None
            used_carry = False
            if step >= carry_start and carry_state is not None and carry_state.shape[1] == 64:
                rolled = torch.roll(carry_state, shifts=1, dims=1)
                keep = (torch.rand((1, 64, 1), device=device) < STATE_CARRY_PROB).to(rolled.dtype)
                init_state = rolled * keep
                used_carry = True

            trim = CARRY_WARMUP_FRAMES if used_carry else WARMUP_FRAMES
            step_out = step_loss(model, data, init_state, trim, rng, device, prefetched=prefetched)
            loss = step_out.loss
            carry_state = (
                step_out.next_state.detach().float() if bool(torch.isfinite(step_out.next_state).all().item()) else None
            )

            optim.zero_grad(set_to_none=True)
            backward(loss)
            _ = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.5)
            step_optimiser(optim)
            sched.step()

            with torch.no_grad():
                for name, val in model.state_dict().items():
                    if step < ema_start or not val.is_floating_point():
                        _ = ema_state[name].copy_(val.detach())
                    else:
                        _ = ema_state[name].mul_(EMA_DECAY).add_(val.detach(), alpha=1.0 - EMA_DECAY)

            if step % 1000 == 0 or step == steps:
                eval_model = SpeechFace(shape).to(device)
                _ = eval_model.load_state_dict(ema_state if step >= ema_start else model.state_dict())
                _ = eval_model.train(False)
                b_res = _evaluate_clips([eval_model], eval_suite.beat_dev, device, tuple(range(EMOTION_COUNT)))
                m_res = _evaluate_clips([eval_model], eval_suite.meld_dev, device, MELD_CLASSES)
                if eval_suite.cremad_dev:
                    c_res = _evaluate_clips([eval_model], eval_suite.cremad_dev, device, CREMAD_CLASSES)
                    combo = 0.40 * b_res.macro_f1 + 0.40 * c_res.macro_f1 + 0.20 * m_res.macro_f1
                    crema_txt = f"crema_dev_f1={c_res.macro_f1:.3f} "
                else:
                    combo = 0.55 * b_res.macro_f1 + 0.45 * m_res.macro_f1
                    crema_txt = ""
                print(
                    f"[emo h={hidden} k={conv_kernel} s={seed}] step {step:4d}/{steps} loss={float(loss.item()):.3f} "
                    + f"beat_dev_f1={b_res.macro_f1:.3f} (bAcc={b_res.balanced_acc:.3f} nFP={b_res.neutral_fp:.2f}) "
                    + crema_txt
                    + f"meld_dev_f1={m_res.macro_f1:.3f} combo={combo:.3f} ({time.monotonic() - t0:.0f}s)",
                    flush=True,
                )
                if combo > best_score:
                    best_score = combo
                    best_state = {key: val.detach().cpu().clone() for key, val in eval_model.state_dict().items()}

    _ = model.load_state_dict(best_state)
    _ = model.train(False)
    return model


@torch.no_grad()
def check_silence_and_drift(models: list[SpeechFace], device: torch.device) -> None:
    sil = silent_room_audio(16, WINDOW_FRAMES * SAMPLES_PER_FRAME, device) * 0.40
    logits = infer_gated_batch(models, sil).logits[:, WARMUP_FRAMES:, :]
    probs = torch.softmax(logits[:, :, :EMOTION_COUNT], dim=-1)
    probs_max_non_neutral = float(probs[:, :, 1:].max().item())
    arousal_max = float(torch.sigmoid(logits[:, :, EMOTION_COUNT]).max().item())
    print(
        f"Silence/Stillair check: max_non_neutral_prob={probs_max_non_neutral:.4f}, max_arousal={arousal_max:.4f}",
        flush=True,
    )


def _print_result(label: str, res: EvalResult) -> None:
    print(
        f"  {label}: macroF1={res.macro_f1:.3f} balAcc={res.balanced_acc:.3f} "
        + f"wAcc={res.weighted_acc:.3f} neutralFP={res.neutral_fp:.3f}",
        flush=True,
    )
    print(f"    per-class F1: { {key: round(val, 3) for key, val in res.per_class_f1.items()} }", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train streaming 8-emotion VoiceEmotionNet (SFTM v2/v3).")
    _ = parser.add_argument("--pseudo", type=Path, default=Path("data/pseudo_277"))
    _ = parser.add_argument("--beat", type=Path, default=Path("data/beat"))
    _ = parser.add_argument("--meld", type=Path, default=Path("data/emotion/meld_cache"))
    _ = parser.add_argument("--cremad", type=Path, default=Path("data/emotion/cremad_cache"))
    _ = parser.add_argument("--teacher-dir", type=Path, default=Path("data/emotion/teacher_targets"))
    _ = parser.add_argument("--feat-dir", type=Path, default=Path("data/emotion/wavlm_bp_10hz"))
    _ = parser.add_argument(
        "--out", type=Path, default=Path("src/SyntheticFaceTracking.FaceModule/Models/voice_emotion.sftm")
    )
    _ = parser.add_argument("--reference", type=Path, default=None)
    _ = parser.add_argument("--steps", type=int, default=7500)
    _ = parser.add_argument("--lr", type=float, default=2.2e-3)
    _ = parser.add_argument("--cmn-alpha", type=float, default=0.012)
    _ = parser.add_argument("--hidden", type=int, default=224)
    _ = parser.add_argument("--members", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_cuda()

    beat_splits = load_beat_train_corpus(Path(args.pseudo))
    meld_tr = load_meld_corpus(Path(args.meld), "train")
    meld_dev = load_meld_corpus(Path(args.meld), "dev")
    meld_test = load_meld_corpus(Path(args.meld), "test")

    cremad_dir = Path(args.cremad)
    cremad_dev_items = (
        corpus_to_eval_items(load_cremad_corpus(cremad_dir, "dev"), max_per_class=200)
        if cache_split_ready(cremad_dir, "dev")
        else []
    )
    cremad_test_items = (
        corpus_to_eval_items(load_cremad_corpus(cremad_dir, "test"), max_per_class=200)
        if cache_split_ready(cremad_dir, "test")
        else []
    )
    teacher_dir = Path(args.teacher_dir)
    feat_dir = Path(args.feat_dir)
    distill: DistillCorpora | None = (
        load_distill_corpora(teacher_dir, feat_dir, cremad_dir, Path(args.meld))
        if distill_files_ready(teacher_dir, feat_dir, cremad_dir, Path(args.meld))
        else None
    )

    beat_dev_items = corpus_to_eval_items(beat_splits.dev, max_per_class=25)
    meld_dev_items = corpus_to_eval_items(meld_dev, max_per_class=200)
    meld_test_items = corpus_to_eval_items(meld_test, max_per_class=500)
    beat_test_items = load_beat_test_clips(Path(args.beat))
    mode = "distilled (BEAT+CREMA-D+MELD+LibriSpeech)" if distill is not None else "supervised (BEAT+MELD)"
    print(
        f"Mode: {mode} | cmn_alpha={float(args.cmn_alpha):.4f} | "
        + f"dev BEAT={len(beat_dev_items)} CREMA-D={len(cremad_dev_items)} MELD={len(meld_dev_items)} | "
        + f"test BEAT={len(beat_test_items)} CREMA-D={len(cremad_test_items)} MELD={len(meld_test_items)}",
        flush=True,
    )

    train_data = TrainData(beat_tr=beat_splits.train, meld_tr=meld_tr, distill=distill)
    eval_suite = EvalSuite(beat_dev=beat_dev_items, cremad_dev=cremad_dev_items, meld_dev=meld_dev_items)
    stats = _estimate_stats(train_data, device)
    hidden = int(args.hidden)
    configs = [(hidden, 5, 401), (hidden, 7, 402)][: int(args.members)]
    models = [
        train_member(
            seed=seed,
            hidden=hidden,
            conv_kernel=kernel,
            cmn_alpha=float(args.cmn_alpha),
            steps=int(args.steps),
            lr=float(args.lr),
            data=train_data,
            eval_suite=eval_suite,
            stats=stats,
            device=device,
        )
        for hidden, kernel, seed in configs
    ]

    print("\n=== UNTOUCHED TEST RESULTS (VOICE EMOTION ENGINE) ===", flush=True)
    b_test = _evaluate_clips(models, beat_test_items, device, tuple(range(EMOTION_COUNT)))
    _print_result("BEAT 4-speaker test (8-class, 20s)", b_test)
    b_post = _evaluate_clips(
        models, beat_test_items, device, tuple(range(EMOTION_COUNT)), lead_silence_sec=10.0, max_speech_sec=4.0
    )
    _print_result("BEAT 4-speaker test (4s after 10s silence)", b_post)
    if cremad_test_items:
        c_test = _evaluate_clips(models, cremad_test_items, device, CREMAD_CLASSES)
        _print_result("CREMA-D 9-speaker test (6-class, 2-3s)", c_test)
    m_test = _evaluate_clips(models, meld_test_items, device, MELD_CLASSES)
    _print_result("MELD 100-speaker test (7-class)", m_test)
    check_silence_and_drift(models, device)

    scores = [round(b_test.per_class_f1.get(name, b_test.macro_f1), 3) for name in EMOTION_CHANNELS]
    info = ExportInfo(name="voice_emotion", delay_ms=80, supported=[True] * OUTPUT_COUNT, scores=scores)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if len(models) == 1:
        write_model(out_path, models[0], info, channels=EMOTION_CHANNELS)
    else:
        write_ensemble(out_path, models, info, channels=EMOTION_CHANNELS)
    print(f"Exported {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

    if args.reference is not None and beat_test_items:
        ref_audio = beat_test_items[0][0][: 10 * SAMPLE_RATE]
        if len(models) == 1:
            write_reference(Path(args.reference), models[0], ref_audio)
        else:
            write_ensemble_reference(Path(args.reference), models, ref_audio)
        print(f"Exported reference {args.reference}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
