from __future__ import annotations

import argparse
import math
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from eye_data import (
    ANIME_FACE_EYE_FRAC,
    ANIME_HEAD_EYE_FRAC,
    BoxEvalSet,
    EvalSuite,
    EyeTrainBatch,
    build_eval_suite,
    load_box_dataset,
    sample_train_batch,
)
from eye_export import EyeExportInfo, quantise_for_reference, write_eye_model, write_eye_reference
from eye_model import EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, EyeFaceNet, decode_detections
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import functional as nn_func
from torch_ops import backward, configure_cuda, from_numpy, seed_all, step_optimiser


def apply_gpu_augment(images: Tensor) -> Tensor:
    batch = int(images.shape[0])
    dev = images.device
    out = images
    bright = torch.empty((batch, 1, 1, 1), device=dev).uniform_(0.55, 1.35)
    contrast = torch.empty((batch, 1, 1, 1), device=dev).uniform_(0.65, 1.35)
    mean = out.mean(dim=(2, 3), keepdim=True)
    out = (out - mean) * contrast + mean * bright

    tint_mask = (torch.rand((batch, 1, 1, 1), device=dev) < 0.42).float()
    tint = torch.empty((batch, 3, 1, 1), device=dev).uniform_(0.68, 1.32)
    out = out * (1.0 - tint_mask + tint_mask * tint)

    glow_mask = (torch.rand((batch, 1, 1, 1), device=dev) < 0.25).float()
    glow_color = torch.empty((batch, 3, 1, 1), device=dev).uniform_(-0.18, 0.28)
    out = out + glow_color * glow_mask

    gray_mask = (torch.rand((batch, 1, 1, 1), device=dev) < 0.12).float()
    luma = out[:, 0:1] * 0.299 + out[:, 1:2] * 0.587 + out[:, 2:3] * 0.114
    out = out * (1.0 - gray_mask) + luma.expand_as(out) * gray_mask

    noise_mask = (torch.rand((batch, 1, 1, 1), device=dev) < 0.30).float()
    noise_sigma = torch.empty((batch, 1, 1, 1), device=dev).uniform_(0.01, 0.08)
    out = out + torch.randn_like(out) * noise_sigma * noise_mask

    blur_mask = (torch.rand((batch, 1, 1, 1), device=dev) < 0.15).float()
    blurred = nn_func.avg_pool2d(out, kernel_size=3, stride=1, padding=1)
    out = out * (1.0 - blur_mask) + blurred * blur_mask

    return out.clamp(-1.0, 1.0)


def centernet_loss(preds: Tensor, heatmap: Tensor, reg: Tensor, mask: Tensor) -> Tensor:
    logits = preds[:, 0]
    probs = torch.sigmoid(logits).clamp(1e-5, 1.0 - 1e-5)
    pos = (heatmap >= 0.999).float()
    neg = 1.0 - pos
    neg_weight = (1.0 - heatmap).pow(4.0)

    pos_loss = -pos * (1.0 - probs).pow(2.0) * torch.log(probs)
    neg_loss = -neg * neg_weight * probs.pow(2.0) * torch.log(1.0 - probs)
    num_pos = pos.sum().clamp(min=1.0)
    neg_denom = max(float(preds.shape[0]) * 0.75, float(num_pos.item()))
    focal = (1.25 * pos_loss.sum() / num_pos) + (neg_loss.sum() / neg_denom)

    empty_frame = (mask.sum(dim=(1, 2)) < 0.5).float()
    if float(empty_frame.sum().item()) > 0.0:
        max_neg_prob = probs.flatten(1).max(dim=1).values
        hard_neg_pen = -(empty_frame * torch.log((1.0 - max_neg_prob).clamp(min=1e-5))).sum() / empty_frame.sum().clamp(
            min=1.0
        )
    else:
        hard_neg_pen = torch.zeros((), device=preds.device)

    pred_dx = torch.sigmoid(preds[:, 1])
    pred_dy = torch.sigmoid(preds[:, 2])
    pred_lw = preds[:, 3].clamp(-4.0, 1.0)
    pred_lh = preds[:, 4].clamp(-4.0, 1.0)

    m_sum = mask.sum().clamp(min=1.0)
    off_loss = (
        nn_func.l1_loss(pred_dx, reg[:, 0], reduction="none") + nn_func.l1_loss(pred_dy, reg[:, 1], reduction="none")
    ) * mask
    size_loss = (
        nn_func.l1_loss(pred_lw, reg[:, 2], reduction="none") + nn_func.l1_loss(pred_lh, reg[:, 3], reduction="none")
    ) * mask
    reg_loss = (off_loss.sum() + 0.5 * size_loss.sum()) / m_sum

    return focal + 0.16 * hard_neg_pen + 1.0 * reg_loss


@dataclass(frozen=True)
class EvalMetrics:
    threshold: float
    anime_face_recall: float
    anime_face_precision: float
    anime_head_recall: float
    anime_head_precision: float
    human_recall: float
    human_precision: float
    empty_room_fp_rate: float
    eye_center_err_px: float


def _evaluate_boxes(
    model: EyeFaceNet,
    eval_set: BoxEvalSet,
    device: torch.device,
    thresholds: list[float],
) -> dict[float, tuple[int, int, int, list[float]]]:
    stats: dict[float, tuple[int, int, int, list[float]]] = {thresh: (0, 0, 0, []) for thresh in thresholds}
    if not eval_set.frames:
        return stats
    raw_preds: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, len(eval_set.frames), 64):
            batch_np = np.stack(eval_set.frames[start : start + 64], axis=0).astype(np.float32) / 127.5 - 1.0
            inp = from_numpy(batch_np).permute(0, 3, 1, 2).to(device)
            raw_preds.append(model(inp).cpu())
    all_raw = torch.cat(raw_preds, dim=0)

    for th in thresholds:
        dets_all = decode_detections(all_raw, score_threshold=th, max_detections=6)
        tp = 0
        fn = 0
        fp = 0
        errs: list[float] = []
        for dets, gts in zip(dets_all, eval_set.gt_boxes, strict=True):
            matched: set[int] = set()
            for det in dets:
                px = (det.norm_x + 1.0) * 0.5 * EYE_INPUT_WIDTH
                py = (1.0 - det.norm_y) * 0.5 * EYE_INPUT_HEIGHT
                best_i = -1
                best_dist = 1e9
                for bi, (x1, y1, x2, y2, ecx, ecy) in enumerate(gts):
                    if bi in matched:
                        continue
                    pad = max(3.5, 0.15 * max(x2 - x1, y2 - y1))
                    if x1 - pad <= px <= x2 + pad and y1 - pad <= py <= y2 + pad:
                        dist = math.hypot(px - ecx, py - ecy)
                        if dist < best_dist:
                            best_dist = dist
                            best_i = bi
                if best_i >= 0:
                    matched.add(best_i)
                    errs.append(best_dist)
                else:
                    fp += 1
            tp += len(matched)
            fn += len(gts) - len(matched)
        stats[th] = (tp, fn, fp, errs)
    return stats


def evaluate_model(
    model: EyeFaceNet,
    suite: EvalSuite,
    device: torch.device,
    thresholds: list[float],
) -> list[EvalMetrics]:
    _ = model.train(False)
    af_stats = _evaluate_boxes(model, suite.anime_face, device, thresholds)
    ah_stats = _evaluate_boxes(model, suite.anime_head, device, thresholds)
    hu_stats = _evaluate_boxes(model, suite.human, device, thresholds)

    neg_preds: list[Tensor] = []
    with torch.no_grad():
        for start in range(0, len(suite.neg_frames), 64):
            batch_np = np.stack(suite.neg_frames[start : start + 64], axis=0).astype(np.float32) / 127.5 - 1.0
            inp = from_numpy(batch_np).permute(0, 3, 1, 2).to(device)
            neg_preds.append(model(inp).cpu())
    if neg_preds:
        all_neg = torch.cat(neg_preds, dim=0)
        max_neg_probs = torch.sigmoid(all_neg[:, 0]).flatten(1).max(dim=1).values.numpy()
    else:
        max_neg_probs = np.empty(0, dtype=np.float32)

    out: list[EvalMetrics] = []
    for th in thresholds:
        af_tp, af_fn, af_fp, af_err = af_stats[th]
        ah_tp, ah_fn, ah_fp, _ = ah_stats[th]
        hu_tp, hu_fn, hu_fp, _ = hu_stats[th]
        fp_rate = float((max_neg_probs >= th).mean()) if len(max_neg_probs) > 0 else 0.0
        out.append(
            EvalMetrics(
                threshold=th,
                anime_face_recall=af_tp / max(1, af_tp + af_fn),
                anime_face_precision=af_tp / max(1, af_tp + af_fp),
                anime_head_recall=ah_tp / max(1, ah_tp + ah_fn),
                anime_head_precision=ah_tp / max(1, ah_tp + ah_fp),
                human_recall=hu_tp / max(1, hu_tp + hu_fn),
                human_precision=hu_tp / max(1, hu_tp + hu_fp),
                empty_room_fp_rate=fp_rate,
                eye_center_err_px=float(np.mean(af_err)) if af_err else 99.0,
            )
        )
    return out


def _f1(recall: float, precision: float) -> float:
    return 2.0 * recall * precision / max(1e-6, recall + precision)


def _composite_score(metrics: EvalMetrics) -> float:
    af_f1 = _f1(metrics.anime_face_recall, metrics.anime_face_precision)
    ah_f1 = _f1(metrics.anime_head_recall, metrics.anime_head_precision)
    hu_f1 = _f1(metrics.human_recall, metrics.human_precision)
    fp_pen = max(0.0, metrics.empty_room_fp_rate - 0.012) * 3.8 + metrics.empty_room_fp_rate * 0.55
    return 0.56 * af_f1 + 0.14 * ah_f1 + 0.30 * hu_f1 - fp_pen


@torch.no_grad()
def mine_hard_negatives(
    model: EyeFaceNet,
    neg_rooms: NDArray[np.uint8],
    device: torch.device,
    top_k: int = 600,
) -> NDArray[np.int64]:
    if top_k <= 0 or len(neg_rooms) == 0:
        return np.empty(0, dtype=np.int64)
    _ = model.train(False)
    scores = np.zeros(len(neg_rooms), dtype=np.float32)
    for start in range(0, len(neg_rooms), 128):
        chunk = neg_rooms[start : start + 128]
        inp = from_numpy(chunk).permute(0, 3, 1, 2).to(device, non_blocking=True).float()
        if inp.shape[2] != EYE_INPUT_HEIGHT or inp.shape[3] != EYE_INPUT_WIDTH:
            inp = nn_func.interpolate(
                inp, size=(EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH), mode="bilinear", align_corners=False
            )
        inp = inp / 127.5 - 1.0
        probs = torch.sigmoid(model(inp)[:, 0]).flatten(1).max(dim=1).values
        scores[start : start + len(chunk)] = probs.cpu().numpy()
    keep_count = min(top_k, len(scores))
    return np.argsort(scores)[-keep_count:].astype(np.int64)


def _format_summary(label: str, metrics: EvalMetrics) -> str:
    lines = [
        f"=== {label} (th={metrics.threshold:.2f}) ===",
        f"  Anime Face:  Recall={metrics.anime_face_recall * 100:.1f}%, Precision={metrics.anime_face_precision * 100:.1f}%, EyeErr={metrics.eye_center_err_px:.2f}px",
        f"  Anime Head:  Recall={metrics.anime_head_recall * 100:.1f}%, Precision={metrics.anime_head_precision * 100:.1f}%",
        f"  Human Face:  Recall={metrics.human_recall * 100:.1f}%, Precision={metrics.human_precision * 100:.1f}%",
        f"  Empty Rooms: FP Rate={metrics.empty_room_fp_rate * 100:.2f}%",
    ]
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description="Train and export EyeFaceNet (SFED v1).")
    _ = parser.add_argument("--cache", type=Path, default=Path("data/eye_faces/cache"))
    _ = parser.add_argument(
        "--out", type=Path, default=Path("src/SyntheticFaceTracking.FaceModule/Models/eye_face.sfed")
    )
    _ = parser.add_argument("--reference", type=Path, default=None)
    _ = parser.add_argument("--checkpoint", type=Path, default=Path("data/eye_faces/eye_face_best.pt"))
    _ = parser.add_argument("--resume", type=Path, default=None)
    _ = parser.add_argument("--steps", type=int, default=12000)
    _ = parser.add_argument("--batch-size", type=int, default=64)
    _ = parser.add_argument("--lr", type=float, default=3e-3)
    _ = parser.add_argument("--eval-every", type=int, default=1000)
    _ = parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_all(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        configure_cuda()
    cache = Path(args.cache)

    t0 = time.monotonic()
    af_tr = load_box_dataset(cache / "anime_face_train.npz", ANIME_FACE_EYE_FRAC)
    af_va = load_box_dataset(cache / "anime_face_valid.npz", ANIME_FACE_EYE_FRAC)
    af_te = load_box_dataset(cache / "anime_face_test.npz", ANIME_FACE_EYE_FRAC)
    ah_tr = load_box_dataset(cache / "anime_head_train.npz", ANIME_HEAD_EYE_FRAC)
    ah_va = load_box_dataset(cache / "anime_head_valid.npz", ANIME_HEAD_EYE_FRAC)
    ah_te = load_box_dataset(cache / "anime_head_test.npz", ANIME_HEAD_EYE_FRAC)
    hu_tr = cast("NDArray[np.uint8]", np.load(cache / "human_faces_train.npy"))
    hu_va = cast("NDArray[np.uint8]", np.load(cache / "human_faces_valid.npy"))
    hu_te = cast("NDArray[np.uint8]", np.load(cache / "human_faces_test.npy"))
    neg_tr = cast("NDArray[np.uint8]", np.load(cache / "ade_neg_train.npy"))
    neg_va = cast("NDArray[np.uint8]", np.load(cache / "ade_neg_valid.npy"))
    neg_te = cast("NDArray[np.uint8]", np.load(cache / "ade_neg_test.npy"))

    val_suite = build_eval_suite(af_va, ah_va, hu_va, neg_va, max_per_set=400)
    test_suite = build_eval_suite(af_te, ah_te, hu_te, neg_te, max_per_set=500)
    print(f"Loaded eye datasets in {time.monotonic() - t0:.1f}s on {device}", flush=True)

    model = EyeFaceNet().to(device)
    if args.resume is not None:
        resumed = cast("dict[str, object]", torch.load(Path(args.resume), map_location=device, weights_only=True))
        _ = model.load_state_dict(cast("dict[str, Tensor]", resumed["state"]))
        print(f"Resumed weights from {args.resume}", flush=True)
    param_count = sum(param.numel() for param in model.parameters())
    print(f"EyeFaceNet params={param_count:,} (~{param_count * 2 / 1024:.1f} KiB fp16)", flush=True)

    optim = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=1e-4)
    steps = int(args.steps)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=steps, eta_min=float(args.lr) * 0.02)
    thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    ckpt_path = Path(args.checkpoint)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    best_score = -1e9
    best_state: dict[str, Tensor] | None = None
    best_th = 0.45
    running_loss = 0.0
    train_start = time.monotonic()
    ema_state: dict[str, Tensor] = {key: val.detach().clone() for key, val in model.state_dict().items()}
    ema_model = EyeFaceNet().to(device)
    ema_decay = 0.996
    ema_start = max(1000, steps // 5)
    hard_neg_box: list[NDArray[np.int64] | None] = [None]

    batch_queue: queue.Queue[EyeTrainBatch] = queue.Queue(maxsize=8)
    stop_event = threading.Event()

    def producer(worker_id: int) -> None:
        local_rng = np.random.default_rng(int(args.seed) + 1009 * (worker_id + 1))
        while not stop_event.is_set():
            item = sample_train_batch(
                int(args.batch_size),
                af_tr,
                ah_tr,
                hu_tr,
                neg_tr,
                local_rng,
                hard_neg_indices=hard_neg_box[0],
            )
            while not stop_event.is_set():
                try:
                    batch_queue.put(item, timeout=0.2)
                    break
                except queue.Full:
                    continue

    workers = [threading.Thread(target=producer, args=(wid,), daemon=True) for wid in range(4)]
    for worker in workers:
        worker.start()

    try:
        for step in range(1, steps + 1):
            _ = model.train(True)
            train_batch = batch_queue.get()
            inp = from_numpy(train_batch.images).permute(0, 3, 1, 2).to(device, non_blocking=True)
            inp = apply_gpu_augment(inp)
            hm = from_numpy(train_batch.heatmaps).to(device, non_blocking=True)
            rg = from_numpy(train_batch.regs).to(device, non_blocking=True)
            mk = from_numpy(train_batch.masks).to(device, non_blocking=True)

            optim.zero_grad(set_to_none=True)
            preds = model(inp)
            loss = centernet_loss(preds, hm, rg, mk)
            backward(loss)
            _ = torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            step_optimiser(optim)
            sched.step()
            running_loss += float(loss.item())

            with torch.no_grad():
                for name, val in model.state_dict().items():
                    if step < ema_start or not val.is_floating_point():
                        _ = ema_state[name].copy_(val.detach())
                    else:
                        _ = ema_state[name].mul_(ema_decay).add_(val.detach(), alpha=1.0 - ema_decay)

            if step % 3000 == 0 and step < steps:
                hard_neg_box[0] = mine_hard_negatives(model, neg_tr, device, top_k=600)

            if step % int(args.eval_every) == 0 or step == steps:
                avg_loss = running_loss / int(args.eval_every)
                running_loss = 0.0
                val_metrics = evaluate_model(model, val_suite, device, thresholds)
                best_m = max(val_metrics, key=_composite_score)
                composite = _composite_score(best_m)
                chosen_state = model.state_dict()
                tag = "raw"
                if step >= ema_start:
                    _ = ema_model.load_state_dict(ema_state)
                    ema_metrics = evaluate_model(ema_model, val_suite, device, thresholds)
                    ema_best = max(ema_metrics, key=_composite_score)
                    ema_comp = _composite_score(ema_best)
                    if ema_comp > composite:
                        best_m = ema_best
                        composite = ema_comp
                        chosen_state = ema_state
                        tag = "ema"
                elapsed = time.monotonic() - train_start
                msg = (
                    f"step {step:5d}/{steps} [{tag}] loss={avg_loss:.3f} th={best_m.threshold:.2f} "
                    + f"af={best_m.anime_face_recall:.3f}/{best_m.anime_face_precision:.3f} "
                    + f"ah={best_m.anime_head_recall:.3f}/{best_m.anime_head_precision:.3f} "
                    + f"hu={best_m.human_recall:.3f}/{best_m.human_precision:.3f} "
                    + f"emptyFP={best_m.empty_room_fp_rate * 100:.2f}% err={best_m.eye_center_err_px:.2f}px "
                    + f"score={composite:.4f} ({elapsed:.0f}s)"
                )
                print(msg, flush=True)
                if composite > best_score:
                    best_score = composite
                    best_th = best_m.threshold
                    best_state = {key: val.detach().cpu().clone() for key, val in chosen_state.items()}
                    torch.save(
                        {
                            "state": best_state,
                            "score_threshold": best_th,
                            "anime_recall": best_m.anime_face_recall,
                            "anime_precision": best_m.anime_face_precision,
                            "empty_room_fp_rate": best_m.empty_room_fp_rate,
                        },
                        ckpt_path,
                    )
    finally:
        stop_event.set()
        for worker in workers:
            worker.join(timeout=2.0)

    if best_state is None:
        raise RuntimeError("Training completed without a valid checkpoint")

    _ = model.load_state_dict(best_state)
    test_metrics = evaluate_model(model, test_suite, device, [best_th])[0]
    print("\n" + _format_summary("UNTOUCHED TEST SET (fp32)", test_metrics), flush=True)

    quantised = quantise_for_reference(model.cpu()).to(device)
    q_metrics = evaluate_model(quantised, test_suite, device, [best_th])[0]
    print(_format_summary("UNTOUCHED TEST SET (fp16 quantised)", q_metrics), flush=True)

    torch.save(
        {
            "state": best_state,
            "score_threshold": best_th,
            "anime_recall": q_metrics.anime_face_recall,
            "anime_precision": q_metrics.anime_face_precision,
            "empty_room_fp_rate": q_metrics.empty_room_fp_rate,
        },
        ckpt_path,
    )

    info = EyeExportInfo(
        name="eye_face",
        score_threshold=best_th,
        anime_recall=q_metrics.anime_face_recall,
        anime_precision=q_metrics.anime_face_precision,
        empty_room_fp_rate=q_metrics.empty_room_fp_rate,
    )
    out_path = Path(args.out)
    write_eye_model(out_path, model.cpu(), info)
    print(f"Exported {out_path} ({out_path.stat().st_size:,} bytes)", flush=True)

    if args.reference is not None:
        ref_frames = np.stack(
            [
                test_suite.anime_face.frames[0],
                test_suite.anime_face.frames[1],
                test_suite.anime_head.frames[0],
                test_suite.human.frames[0],
                test_suite.neg_frames[0],
                test_suite.neg_frames[1],
            ],
            axis=0,
        )
        write_eye_reference(Path(args.reference), model.cpu(), ref_frames)
        print(f"Exported reference {args.reference}", flush=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
