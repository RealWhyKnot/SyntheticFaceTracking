from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from augment import silent_room_audio
from clips import SAMPLE_RATE, SAMPLES_PER_FRAME
from emotion_data import (
    EMOTION_CHANNELS,
    EMOTION_COUNT,
    MELD_CLASSES,
    OUTPUT_COUNT,
    WINDOW_FRAMES,
    EmotionCorpus,
    corpus_to_eval_items,
    load_beat_test_clips,
    load_beat_train_corpus,
    load_meld_corpus,
    sample_batch,
)
from emotion_data import (
    frame_targets as _frame_targets,
)
from export import ExportInfo, write_ensemble, write_ensemble_reference, write_model, write_reference
from model import MEL_BANDS, ModelShape, SpeechFace
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as nn_func
from torch_ops import autocast_bf16, backward, configure_cuda, from_numpy, seed_all, step_optimiser

WARMUP_FRAMES = 25
CARRY_WARMUP_FRAMES = 65
STATE_CARRY_PROB = 0.30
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


def _estimate_stats(beat_tr: EmotionCorpus, meld_tr: EmotionCorpus, device: torch.device) -> FeatureStats:
    rng = np.random.default_rng(7)
    feats_mod = SpeechFace(ModelShape(hidden=64, layers=1, outputs=OUTPUT_COUNT)).features.to(device)
    acc_sum = torch.zeros(MEL_BANDS, device=device, dtype=torch.float64)
    acc_sq = torch.zeros(MEL_BANDS, device=device, dtype=torch.float64)
    count = 0
    with torch.no_grad():
        for _ in range(20):
            batch = sample_batch(64, beat_tr, meld_tr, rng, device)
            mel = feats_mod(batch.noisy).double()
            acc_sum += mel.sum(dim=(0, 1))
            acc_sq += mel.square().sum(dim=(0, 1))
            count += int(mel.shape[0] * mel.shape[1])
    mean = (acc_sum / max(1, count)).float()
    var = (acc_sq / max(1, count) - mean.double().square()).clamp_min(1e-4)
    return FeatureStats(mean=mean, scale=(1.0 / var.sqrt()).float())


@torch.no_grad()
def _evaluate_clips(
    models: list[SpeechFace],
    items: list[tuple[NDArray[np.int16], int]],
    device: torch.device,
    valid_classes: tuple[int, ...],
) -> EvalResult:
    cm = np.zeros((EMOTION_COUNT, EMOTION_COUNT), dtype=np.int64)
    for audio_i16, true_lbl in items:
        if true_lbl not in valid_classes:
            continue
        seg = np.asarray(audio_i16[: SAMPLE_RATE * 20], dtype=np.float32) / 32768.0
        if len(seg) < SAMPLE_RATE // 2:
            continue
        au = from_numpy(seg).to(device)[None, :]
        frame_rms = (
            au[:, : (au.shape[1] // SAMPLES_PER_FRAME) * SAMPLES_PER_FRAME]
            .reshape(1, -1, SAMPLES_PER_FRAME)
            .square()
            .mean(dim=-1)
            .sqrt()[0]
        )
        logits_sum: Tensor | None = None
        for member in models:
            out = member(au)[0, :, :EMOTION_COUNT].float()
            logits_sum = out if logits_sum is None else logits_sum + out
        assert logits_sum is not None
        logits = logits_sum / float(len(models))
        frame_count = min(len(logits), len(frame_rms))
        probs = torch.softmax(logits[:frame_count], dim=-1)
        active = frame_rms[:frame_count] > 0.008
        if int(active.sum().item()) >= 10:
            mean_p = probs[active].mean(dim=0).cpu().numpy()
        else:
            mean_p = probs[min(WARMUP_FRAMES, frame_count - 1) :].mean(dim=0).cpu().numpy()
        allowed = np.asarray([mean_p[cls] for cls in valid_classes], dtype=np.float32)
        pred_lbl = valid_classes[int(np.argmax(allowed))]
        cm[true_lbl, pred_lbl] += 1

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
        macro_f1=float(np.mean(list(f1s.values()))),
        balanced_acc=float(np.mean(recalls)),
        weighted_acc=correct / max(1.0, total),
        neutral_fp=neutral_fp,
        per_class_f1=f1s,
    )


def _spec_augment_mel(mel: Tensor) -> Tensor:
    batch, frames, bands = mel.shape
    out = mel.clone()
    for _ in range(2):
        f_w = int(torch.randint(1, 6, (1,)).item())
        f_0 = int(torch.randint(0, max(1, bands - f_w), (1,)).item())
        mask = (torch.rand((batch, 1, 1), device=mel.device) < 0.45).to(out.dtype)
        fill = out.mean(dim=(1, 2), keepdim=True)
        out[:, :, f_0 : f_0 + f_w] = out[:, :, f_0 : f_0 + f_w] * (1.0 - mask) + fill * mask
    t_w = int(torch.randint(4, 24, (1,)).item())
    t_0 = int(torch.randint(0, max(1, frames - t_w), (1,)).item())
    t_mask = (torch.rand((batch, 1, 1), device=mel.device) < 0.35).to(out.dtype)
    fill_t = out.mean(dim=(1, 2), keepdim=True)
    out[:, t_0 : t_0 + t_w, :] = out[:, t_0 : t_0 + t_w, :] * (1.0 - t_mask) + fill_t * t_mask
    return out


def train_member(
    seed: int,
    hidden: int,
    conv_kernel: int,
    steps: int,
    lr: float,
    beat_tr: EmotionCorpus,
    meld_tr: EmotionCorpus,
    beat_dev_items: list[tuple[NDArray[np.int16], int]],
    meld_dev_items: list[tuple[NDArray[np.int16], int]],
    stats: FeatureStats,
    device: torch.device,
) -> SpeechFace:
    seed_all(seed)
    shape = ModelShape(
        hidden=hidden, layers=2, outputs=OUTPUT_COUNT, conv_kernel=conv_kernel, cmn_alpha=0.005, use_delta=True
    )
    model = SpeechFace(shape, dropout=0.25, input_dropout=0.08).to(device)
    with torch.no_grad():
        _ = model.get_buffer("mean").copy_(stats.mean)
        _ = model.get_buffer("scale").copy_(stats.scale)
    ema_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
    best_score = -1.0
    best_state = {key: val.detach().cpu().clone() for key, val in model.state_dict().items()}

    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.025)
    warmup_steps = min(500, max(100, steps // 16))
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
    carry_state: Tensor | None = None
    ema_start = int(steps * 0.45)
    carry_start = int(steps * 0.20)
    t0 = time.monotonic()

    for step in range(1, steps + 1):
        _ = model.train(True)
        batch = sample_batch(64, beat_tr, meld_tr, rng, device)
        targets = _frame_targets(batch.clean, batch.labels, device)

        init_state: Tensor | None = None
        used_carry = False
        if step >= carry_start and carry_state is not None and carry_state.shape[1] == 64:
            rolled = torch.roll(carry_state, shifts=1, dims=1)
            keep = (torch.rand((1, 64, 1), device=device) < STATE_CARRY_PROB).to(rolled.dtype)
            init_state = rolled * keep
            used_carry = True

        trim = CARRY_WARMUP_FRAMES if used_carry else WARMUP_FRAMES
        with autocast_bf16(device, device.type == "cuda"):
            mel = _spec_augment_mel(model.features(batch.noisy))
            encoded = model.from_mel_hidden_stateful(mel, init_state)
            raw_out = model.decode(model.output_drop(encoded.hidden))
            emo_logits = raw_out[:, trim:, :EMOTION_COUNT].float()
            arousal_pred = torch.sigmoid(raw_out[:, trim:, EMOTION_COUNT].float())
            log_probs = nn_func.log_softmax(emo_logits, dim=-1)
            p_tgt = targets.probs[:, trim:, :]
            a_tgt = targets.arousal[:, trim:]
            v_w = 0.40 + 0.60 * targets.voiced[:, trim:]
            probs_pred = torch.softmax(emo_logits, dim=-1)
            pt = (p_tgt * probs_pred).sum(dim=-1).clamp(1e-4, 1.0)
            focal_mod = (1.0 - pt).pow(1.25)
            ce = -(p_tgt * log_probs).sum(dim=-1) * (0.40 + 0.60 * focal_mod)
            loss_emo = (ce * v_w).sum() / v_w.sum().clamp_min(1.0)
            loss_arousal = nn_func.smooth_l1_loss(arousal_pred, a_tgt)
            sil_mask = (targets.voiced[:, trim:] < 0.05).float()
            sil_pen = (
                ((1.0 - probs_pred[:, :, 0]).square() + arousal_pred.square()) * sil_mask
            ).sum() / sil_mask.sum().clamp_min(1.0)
            loss = loss_emo + 0.45 * loss_arousal + 0.70 * sil_pen

        carry_state = encoded.state.detach().float() if bool(torch.isfinite(encoded.state).all().item()) else None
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
            b_res = _evaluate_clips([eval_model], beat_dev_items, device, tuple(range(EMOTION_COUNT)))
            m_res = _evaluate_clips([eval_model], meld_dev_items, device, MELD_CLASSES)
            combo = 0.55 * b_res.macro_f1 + 0.45 * m_res.macro_f1
            print(
                f"[emo h={hidden} k={conv_kernel} s={seed}] step {step:4d}/{steps} loss={float(loss.item()):.3f} "
                + f"beat_dev_f1={b_res.macro_f1:.3f} (bAcc={b_res.balanced_acc:.3f} nFP={b_res.neutral_fp:.2f}) "
                + f"meld_dev_f1={m_res.macro_f1:.3f} (wAcc={m_res.weighted_acc:.3f}) combo={combo:.3f} ({time.monotonic() - t0:.0f}s)",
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
    sil = silent_room_audio(16, WINDOW_FRAMES * SAMPLES_PER_FRAME, device)
    probs_max_non_neutral = 0.0
    arousal_max = 0.0
    for idx in range(16):
        logits_sum: Tensor | None = None
        for member in models:
            out = member(sil[idx : idx + 1])[0, WARMUP_FRAMES:].float()
            logits_sum = out if logits_sum is None else logits_sum + out
        assert logits_sum is not None
        logits = logits_sum / float(len(models))
        probs = torch.softmax(logits[:, :EMOTION_COUNT], dim=-1)
        non_neut = float(probs[:, 1:].max().item())
        ar = float(torch.sigmoid(logits[:, EMOTION_COUNT]).max().item())
        probs_max_non_neutral = max(probs_max_non_neutral, non_neut)
        arousal_max = max(arousal_max, ar)
    print(
        f"Silence/Stillair check: max_non_neutral_prob={probs_max_non_neutral:.4f}, max_arousal={arousal_max:.4f}",
        flush=True,
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train streaming 8-emotion VoiceEmotionNet (SFTM v2/v3).")
    _ = parser.add_argument("--pseudo", type=Path, default=Path("data/pseudo_277"))
    _ = parser.add_argument("--beat", type=Path, default=Path("data/beat"))
    _ = parser.add_argument("--meld", type=Path, default=Path("data/emotion/meld_cache"))
    _ = parser.add_argument(
        "--out", type=Path, default=Path("src/SyntheticFaceTracking.FaceModule/Models/voice_emotion.sftm")
    )
    _ = parser.add_argument("--reference", type=Path, default=None)
    _ = parser.add_argument("--steps", type=int, default=9000)
    _ = parser.add_argument("--lr", type=float, default=2.2e-3)
    _ = parser.add_argument("--members", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_cuda()

    beat_splits = load_beat_train_corpus(Path(args.pseudo))
    beat_tr = beat_splits.train
    beat_dev = beat_splits.dev
    meld_tr = load_meld_corpus(Path(args.meld), "train")
    meld_dev = load_meld_corpus(Path(args.meld), "dev")
    meld_test = load_meld_corpus(Path(args.meld), "test")

    beat_dev_items = corpus_to_eval_items(beat_dev, max_per_class=25)
    meld_dev_items = corpus_to_eval_items(meld_dev, max_per_class=200)
    meld_test_items = corpus_to_eval_items(meld_test, max_per_class=500)
    beat_test_items = load_beat_test_clips(Path(args.beat))
    beat_tr_count = sum(len(vals) for vals in beat_tr.by_class.values())
    meld_tr_count = sum(len(vals) for vals in meld_tr.by_class.values())
    print(
        f"Loaded BEAT train={beat_tr_count} dev={len(beat_dev_items)} test={len(beat_test_items)} | "
        + f"MELD train={meld_tr_count} dev={len(meld_dev_items)} test={len(meld_test_items)}",
        flush=True,
    )

    stats = _estimate_stats(beat_tr, meld_tr, device)
    configs = [(192, 5, 401), (192, 7, 402)][: int(args.members)]
    models: list[SpeechFace] = []
    for hidden, kernel, seed in configs:
        models.append(
            train_member(
                seed=seed,
                hidden=hidden,
                conv_kernel=kernel,
                steps=int(args.steps),
                lr=float(args.lr),
                beat_tr=beat_tr,
                meld_tr=meld_tr,
                beat_dev_items=beat_dev_items,
                meld_dev_items=meld_dev_items,
                stats=stats,
                device=device,
            )
        )

    b_test = _evaluate_clips(models, beat_test_items, device, tuple(range(EMOTION_COUNT)))
    m_test = _evaluate_clips(models, meld_test_items, device, MELD_CLASSES)
    print("\n=== UNTOUCHED TEST RESULTS (VOICE EMOTION ENGINE) ===", flush=True)
    print(
        f"  BEAT 4-speaker test (8-class): macroF1={b_test.macro_f1:.3f} balAcc={b_test.balanced_acc:.3f} "
        + f"wAcc={b_test.weighted_acc:.3f} neutralFP={b_test.neutral_fp:.3f}",
        flush=True,
    )
    print(f"    per-class F1: { {key: round(val, 3) for key, val in b_test.per_class_f1.items()} }", flush=True)
    print(
        f"  MELD 100-speaker test (7-class): macroF1={m_test.macro_f1:.3f} balAcc={m_test.balanced_acc:.3f} "
        + f"wAcc={m_test.weighted_acc:.3f} neutralFP={m_test.neutral_fp:.3f}",
        flush=True,
    )
    print(f"    per-class F1: { {key: round(val, 3) for key, val in m_test.per_class_f1.items()} }", flush=True)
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
