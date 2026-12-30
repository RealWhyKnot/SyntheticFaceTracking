from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import torch
from clips import FACE_RATE, SAMPLE_RATE, Clip
from dataset import DEV_SPEAKERS, OUTPUT_COLUMNS, TEST_SPEAKERS, Batch, Split, Windows, augment, load_beat
from export import ExportInfo, write_model, write_reference
from expressions import MOUTH_CHANNELS
from model import MEL_BANDS, AuxHeads, ModelShape, SpeechFace
from output import atomic_output
from phonemes import BILABIAL_IDS, EMOTION_COUNT, PHONE_COUNT
from torch import Tensor
from torch_ops import autocast_bf16, autocast_fp16, backward, configure_cuda, seed_all, step_optimiser

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).parent.parent
MODELS = ROOT / "data" / "models"
HELD_OUT_SPEAKERS = ("beat-5", "beat-12", "beat-20", "beat-28")
WINDOW_FRAMES = 8 * FACE_RATE
WARMUP_FRAMES = FACE_RATE // 2
REFERENCE_S = 20
SUPPORTED_CORRELATION = 0.2
MOVES_AT_LEAST = 0.005
MAX_EVAL_FRAMES = 24_000
LOW_SIGNAL_CHANNELS = frozenset({"jawLeft", "jawRight", "mouthLeft", "mouthRight"})
BILABIAL_CHANNELS = frozenset(
    {
        "jawOpen",
        "mouthClose",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthFunnel",
    }
)
AUX_PHONE_WEIGHT = 0.15
AUX_EMOTION_WEIGHT = 0.0
BILABIAL_BOOST = 1.5
EMA_DECAY = 0.995
STATE_CARRY_PROB = 0.60


@dataclass
class Score:
    correlation: Tensor
    agreement: Tensor
    reach: Tensor
    moves: Tensor

    def supported(self) -> Tensor:
        return (self.correlation >= SUPPORTED_CORRELATION) & self.moves

    def overall(self) -> float:
        if not bool(self.moves.any()):
            return float("-inf")
        return float(self.agreement[self.moves].mean()) + 0.5 * float(self.correlation[self.moves].mean())

    def enabled_mask(self) -> Tensor:
        mask = torch.tensor(
            [name not in LOW_SIGNAL_CHANNELS for name in MOUTH_CHANNELS],
            device=self.moves.device,
            dtype=torch.bool,
        )
        return mask & self.moves

    def enabled_overall(self) -> float:
        mask = self.enabled_mask()
        if not bool(mask.any()):
            return self.overall()
        return float(self.agreement[mask].mean()) + 0.5 * float(self.correlation[mask].mean())


def channel_loss_weights(device: torch.device) -> Tensor:
    return torch.tensor(
        [0.15 if name in LOW_SIGNAL_CHANNELS else 1.0 for name in MOUTH_CHANNELS],
        device=device,
        dtype=torch.float32,
    )


def bilabial_channel_mask(device: torch.device) -> Tensor:
    return torch.tensor(
        [name in BILABIAL_CHANNELS for name in MOUTH_CHANNELS],
        device=device,
        dtype=torch.bool,
    )


def agreement(predicted: Tensor, actual: Tensor, weight: Tensor) -> Tensor:
    total = weight.sum((0, 1)).clamp_min(1.0)
    mean_p = (predicted * weight).sum((0, 1)) / total
    mean_a = (actual * weight).sum((0, 1)) / total
    spread_p = ((predicted - mean_p).square() * weight).sum((0, 1)) / total
    spread_a = ((actual - mean_a).square() * weight).sum((0, 1)) / total
    shared = ((predicted - mean_p) * (actual - mean_a) * weight).sum((0, 1)) / total
    return 2.0 * shared / (spread_p + spread_a + (mean_p - mean_a).square() + 1e-6)


def face_loss(
    predicted: Tensor,
    actual: Tensor,
    weight: Tensor,
    spread: Tensor,
    channel_weights: Tensor | None = None,
) -> Tensor:
    pred_n = predicted[:, WARMUP_FRAMES:].float() / spread
    act_n = actual[:, WARMUP_FRAMES:].float() / spread
    weights = weight[:, WARMUP_FRAMES:].float()
    if channel_weights is not None:
        weights = weights * channel_weights[None, None, :]
    total = weights.sum().clamp_min(1.0)
    position = (torch.nn.functional.smooth_l1_loss(pred_n, act_n, reduction="none") * weights).sum() / total
    steps = weights[:, 1:] * weights[:, :-1]
    speed = torch.nn.functional.smooth_l1_loss(pred_n.diff(dim=1), act_n.diff(dim=1), reduction="none")
    known = weights.sum((0, 1)) > 0
    if not bool(known.any()):
        return position
    concordance = agreement(pred_n, act_n, weights)
    if channel_weights is not None:
        cw = channel_weights[known]
        conc_term = (concordance[known] * cw).sum() / cw.sum().clamp_min(1e-6)
    else:
        conc_term = concordance[known].mean()
    return position + 1.5 * (speed * steps).sum() / total + (1.0 - conc_term)


def loss_of(predicted: Tensor, batch: Batch, spread: Tensor) -> Tensor:
    return face_loss(predicted, batch.face, batch.weight, spread)


def _accumulate_clip(sums: Tensor, predicted_all: Tensor, clip: Clip, device: torch.device) -> None:
    valid = torch.as_tensor(clip.valid, device=device)
    count = int(valid.sum().item())
    if count < FACE_RATE:
        return
    predicted = predicted_all[valid].float().clamp(0.0, 1.0)
    actual = torch.as_tensor(clip.face[:, OUTPUT_COLUMNS], device=device)[valid].float()
    centred_p, centred_a = predicted - predicted.mean(0), actual - actual.mean(0)
    size_p, size_a = centred_p.square().mean(0).sqrt(), centred_a.square().mean(0).sqrt()
    share = (size_a > MOVES_AT_LEAST).float() * float(count)
    shared = (centred_p * centred_a).mean(0)
    offset = (predicted.mean(0) - actual.mean(0)).square()
    sums[0] += share * shared / (size_p * size_a + 1e-6)
    sums[1] += share * 2.0 * shared / (size_p.square() + size_a.square() + offset + 1e-9)
    sums[2] += share * size_p / size_a.clamp_min(1e-6)
    sums[3] += share


@torch.no_grad()
def evaluate(model: SpeechFace, clips: list[Clip], device: torch.device, batch_size: int = 8) -> Score:
    _ = model.train(False)
    sums = torch.zeros(4, len(OUTPUT_COLUMNS), device=device)
    ordered = sorted((clip for clip in clips if int(clip.valid.sum()) >= FACE_RATE), key=lambda clip: len(clip.face))
    cursor = 0
    while cursor < len(ordered):
        chunk: list[Clip] = []
        max_len = 0
        while cursor < len(ordered) and len(chunk) < batch_size:
            candidate = ordered[cursor]
            next_max = max(max_len, len(candidate.face))
            if chunk and next_max * (len(chunk) + 1) > MAX_EVAL_FRAMES:
                break
            chunk.append(candidate)
            max_len = next_max
            cursor += 1
        max_audio = max(len(clip.audio) for clip in chunk)
        audio_batch = torch.zeros(len(chunk), max_audio, device=device, dtype=torch.float32)
        for index, clip in enumerate(chunk):
            audio_batch[index, : len(clip.audio)] = torch.as_tensor(clip.audio, device=device).float() / 32768.0
        predicted_batch = model(audio_batch)
        for index, clip in enumerate(chunk):
            _accumulate_clip(sums, predicted_batch[index, : len(clip.face)], clip, device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    _ = model.train()
    frames = sums[3].clamp_min(1.0)
    return Score(sums[0] / frames, sums[1] / frames, sums[2] / frames, sums[3] > 0)


def set_feature_scale(model: SpeechFace, windows: Windows) -> None:
    with torch.no_grad():
        columns = torch.cat(
            [
                model.features(augment(windows.draw(32), mic_corrupt=False).audio).reshape(-1, MEL_BANDS)
                for _ in range(8)
            ]
        )
        _ = model.get_buffer("mean").copy_(columns.mean(0))
        _ = model.get_buffer("scale").copy_(1.0 / columns.std(0).clamp_min(1e-3))


def snapshot(model: SpeechFace) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def load_teachers(paths: list[Path], device: torch.device) -> list[SpeechFace]:
    teachers: list[SpeechFace] = []
    for path in paths:
        payload = cast("dict[str, object]", torch.load(path, map_location=device, weights_only=True))
        shape_dict = cast("dict[str, object]", payload["shape"])
        shape = ModelShape(
            hidden=int(cast("int", shape_dict["hidden"])),
            layers=int(cast("int", shape_dict["layers"])),
            outputs=int(cast("int", shape_dict["outputs"])),
            conv_kernel=int(cast("int", shape_dict.get("conv_kernel", 5))),
            cmn_alpha=float(cast("float", shape_dict.get("cmn_alpha", 0.005))),
            use_delta=bool(shape_dict.get("use_delta", True)),
        )
        teacher = SpeechFace(shape).to(device)
        _ = teacher.load_state_dict(cast("dict[str, Tensor]", payload["state"]))
        _ = teacher.train(False)
        for param in teacher.parameters():
            param.requires_grad = False
        teachers.append(teacher)
    return teachers


def bilabial_weights(batch: Batch, bilabial_mask: Tensor) -> Tensor:
    if batch.phones is None:
        return batch.weight
    is_bilabial = torch.zeros_like(batch.phones, dtype=torch.bool)
    for phone_id in BILABIAL_IDS:
        is_bilabial = is_bilabial | (batch.phones == phone_id)
    boost = torch.where(is_bilabial[:, :, None] & bilabial_mask[None, None, :], BILABIAL_BOOST, 1.0)
    return batch.weight * boost


def aux_loss(aux: AuxHeads, hidden: Tensor, batch: Batch) -> Tensor:
    trimmed = hidden[:, WARMUP_FRAMES:].float()
    if trimmed.shape[1] == 0:
        return trimmed.new_tensor(0.0)
    preds = aux(trimmed)
    total = trimmed.new_tensor(0.0)
    if batch.phones is not None:
        target_phones = batch.phones[:, WARMUP_FRAMES:]
        phone_loss = torch.nn.functional.cross_entropy(preds.phones.reshape(-1, PHONE_COUNT), target_phones.reshape(-1))
        total = total + AUX_PHONE_WEIGHT * phone_loss
    if AUX_EMOTION_WEIGHT > 0.0 and batch.emotion is not None:
        voiced = (
            ~batch.is_silent.squeeze(1)
            if batch.is_silent is not None
            else torch.ones(trimmed.shape[0], device=trimmed.device, dtype=torch.bool)
        )
        if bool(voiced.any()):
            pooled = preds.emotions[voiced].mean(dim=1)
            emo_loss = torch.nn.functional.cross_entropy(pooled, batch.emotion[voiced])
            total = total + AUX_EMOTION_WEIGHT * emo_loss
    return total


@torch.no_grad()
def _teacher_targets(teachers: list[SpeechFace], batch: Batch, device: torch.device) -> Tensor:
    clean = batch.clean_audio if batch.clean_audio is not None else batch.audio
    with autocast_fp16(device, device.type == "cuda"):
        accum = torch.zeros_like(batch.face, dtype=torch.float32)
        for teacher in teachers:
            accum = accum + teacher(clean).float().clamp(0.0, 1.0)
        targets = accum / float(len(teachers))
    if batch.is_silent is not None:
        targets = torch.where(batch.is_silent[:, :, None], torch.zeros_like(targets), targets)
    silent_clean = clean.reshape(clean.shape[0], batch.face.shape[1], -1).abs().max(dim=-1).values < 1e-6
    return torch.where(silent_clean[:, :, None], torch.zeros_like(targets), targets)


def _update_ema(ema_state: dict[str, Tensor], model: SpeechFace, decay: float) -> None:
    with torch.no_grad():
        for name, value in model.state_dict().items():
            if value.is_floating_point():
                _ = ema_state[name].mul_(decay).add_(value.detach(), alpha=1.0 - decay)
            else:
                _ = ema_state[name].copy_(value.detach())


@dataclass(frozen=True)
class ScoreMetadata:
    supported: list[bool]
    scores: list[float]


def _save_checkpoint(
    path: Path,
    model: SpeechFace,
    state: dict[str, Tensor],
    supported: list[bool],
    scores: list[float],
    val_speakers: tuple[str, ...],
    test_speakers: tuple[str, ...],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with atomic_output(path) as stream:
        torch.save(
            {
                "shape": asdict(model.shape),
                "state": {key: value.cpu() for key, value in state.items()},
                "supported": supported,
                "scores": scores,
                "val_speakers": list(val_speakers),
                "test_speakers": list(test_speakers),
            },
            stream,
        )


def score_metadata(score: Score) -> ScoreMetadata:
    supported_tensor = score.supported().cpu()
    corr_tensor = score.correlation.cpu()
    supported = [bool(supported_tensor[index].item()) for index in range(len(MOUTH_CHANNELS))]
    scores = [round(float(corr_tensor[index].item()), 3) for index in range(len(MOUTH_CHANNELS))]
    return ScoreMetadata(supported=supported, scores=scores)


def fit(
    model: SpeechFace,
    split: Split,
    args: argparse.Namespace,
    device: torch.device,
    teachers: list[SpeechFace] | None = None,
    checkpoint_path: Path | None = None,
    val_speakers: tuple[str, ...] = (),
    test_speakers: tuple[str, ...] = (),
    keep_feature_scale: bool = False,
) -> Score:
    windows = Windows(split.train, WINDOW_FRAMES, device, int(args.seed))
    if not keep_feature_scale:
        set_feature_scale(model, windows)
    spread = windows.spread()
    channel_weights = channel_loss_weights(device)
    bilabial_mask = bilabial_channel_mask(device)
    use_amp = bool(args.bf16)
    use_aux = not bool(args.no_aux)
    mic_corrupt = not bool(args.clean_teacher)
    if device.type == "cuda":
        configure_cuda()
    aux = AuxHeads(model.shape.hidden, PHONE_COUNT, EMOTION_COUNT).to(device) if use_aux else None
    params = list(model.parameters()) + (list(aux.parameters()) if aux is not None else [])
    optimiser = torch.optim.AdamW(params, lr=float(args.rate), weight_decay=0.02)
    steps = int(args.steps)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        float(args.rate),
        total_steps=steps,
        pct_start=0.08,
    )
    ema_state = snapshot(model)
    ema_start = int(steps * 0.70)
    has_val = len(split.held_out) > 0
    best_score = evaluate(model, split.held_out, device) if has_val else None
    best_state = snapshot(model)
    if best_score is not None:
        LOG.info("start: en28 %.3f all32 %.3f", best_score.enabled_overall(), best_score.overall())
    started = time.monotonic()
    distill_w = float(args.distill_weight)
    active_teachers = teachers or []
    carry_state: Tensor | None = None

    for step in range(1, steps + 1):
        batch = augment(windows.draw(int(args.batch)), mic_corrupt=mic_corrupt)
        weight = bilabial_weights(batch, bilabial_mask)
        teacher_face = _teacher_targets(active_teachers, batch, device) if active_teachers else None
        init_state: Tensor | None = None
        if carry_state is not None and carry_state.shape[1] == batch.audio.shape[0]:
            rolled = torch.roll(carry_state, shifts=1, dims=1)
            keep_mask = (torch.rand((1, batch.audio.shape[0], 1), device=device) < STATE_CARRY_PROB).to(rolled.dtype)
            init_state = rolled * keep_mask
        with autocast_bf16(device, use_amp):
            encoded = model.encode_hidden_stateful(batch.audio, init_state)
            hidden = encoded.hidden
            next_state = encoded.state
            predicted = model.decode(model.output_drop(hidden))
            hard = face_loss(predicted, batch.face, weight, spread, channel_weights)
            if teacher_face is not None:
                distill = face_loss(predicted, teacher_face, weight, spread, channel_weights)
                loss = (1.0 - distill_w) * hard + distill_w * distill
            else:
                loss = hard
            if aux is not None:
                loss = loss + aux_loss(aux, hidden, batch)
        if bool(torch.isfinite(next_state).all().item()):
            carry_state = next_state.detach().float()
        else:
            carry_state = None
        optimiser.zero_grad(set_to_none=True)
        backward(loss)
        _ = torch.nn.utils.clip_grad_norm_(params, 1.0)
        step_optimiser(optimiser)
        schedule.step()
        if step >= ema_start:
            _update_ema(ema_state, model, EMA_DECAY)
        else:
            ema_state = snapshot(model)

        if step % int(args.check_every) == 0 or step == steps:
            if has_val:
                score = evaluate(model, split.held_out, device)
                en_mask = score.enabled_mask()
                en_corr = float(score.correlation[en_mask].mean())
                en_agree = float(score.agreement[en_mask].mean())
                LOG.info(
                    "step %d loss %.3f en28 %.4f (corr %.4f agree %.4f) all32 %.4f (%.0f s)",
                    step,
                    loss.item(),
                    score.enabled_overall(),
                    en_corr,
                    en_agree,
                    score.overall(),
                    time.monotonic() - started,
                )
                if best_score is None or score.enabled_overall() > best_score.enabled_overall():
                    best_score, best_state = score, snapshot(model)
                    if checkpoint_path is not None:
                        meta = score_metadata(best_score)
                        _save_checkpoint(
                            checkpoint_path,
                            model,
                            best_state,
                            meta.supported,
                            meta.scores,
                            val_speakers,
                            test_speakers,
                        )
                if step >= ema_start:
                    current_state = snapshot(model)
                    _ = model.load_state_dict(ema_state)
                    ema_score = evaluate(model, split.held_out, device)
                    LOG.info(
                        "step %d ema   en28 %.4f (corr %.4f agree %.4f) all32 %.4f",
                        step,
                        ema_score.enabled_overall(),
                        float(ema_score.correlation[ema_score.enabled_mask()].mean()),
                        float(ema_score.agreement[ema_score.enabled_mask()].mean()),
                        ema_score.overall(),
                    )
                    if ema_score.enabled_overall() > best_score.enabled_overall():
                        best_score, best_state = ema_score, snapshot(model)
                        if checkpoint_path is not None:
                            meta = score_metadata(best_score)
                            _save_checkpoint(
                                checkpoint_path,
                                model,
                                best_state,
                                meta.supported,
                                meta.scores,
                                val_speakers,
                                test_speakers,
                            )
                    _ = model.load_state_dict(current_state)
            else:
                LOG.info("step %d loss %.3f (%.0f s)", step, loss.item(), time.monotonic() - started)

    if has_val and best_score is not None:
        _ = model.load_state_dict(best_state)
        return best_score
    _ = model.load_state_dict(ema_state)
    eval_clips = split.test if split.test else split.train[:16]
    return evaluate(model, eval_clips, device)


def report(score: Score, label: str = "validation") -> None:
    en_mask = score.enabled_mask()
    LOG.info(
        "%s summary: en28 corr=%.4f agree=%.4f reach=%.3f overall=%.4f | all32 corr=%.4f agree=%.4f overall=%.4f",
        label,
        float(score.correlation[en_mask].mean()),
        float(score.agreement[en_mask].mean()),
        float(score.reach[en_mask].mean()),
        score.enabled_overall(),
        float(score.correlation[score.moves].mean()),
        float(score.agreement[score.moves].mean()),
        score.overall(),
    )
    LOG.info("%-22s corr  agree reach used", "channel")
    for index, name in enumerate(MOUTH_CHANNELS):
        used = "yes" if bool(score.supported()[index]) else "-"
        LOG.info(
            "%-22s %.2f  %.2f  %.2f  %s",
            name,
            score.correlation[index],
            score.agreement[index],
            score.reach[index],
            used,
        )


def _parse_speakers(value: str) -> tuple[str, ...]:
    return tuple(item.strip() for item in value.split(",") if item.strip())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the universal BEAT voice-to-face model.")
    _ = parser.add_argument("--data", type=Path, default=ROOT / "data" / "beat")
    _ = parser.add_argument("--textgrids", type=Path, default=None)
    _ = parser.add_argument("--output", type=Path, default=MODELS)
    _ = parser.add_argument("--name", default="base")
    _ = parser.add_argument("--steps", type=int, default=12000)
    _ = parser.add_argument("--rate", type=float, default=2e-3)
    _ = parser.add_argument("--batch", type=int, default=64)
    _ = parser.add_argument("--hidden", type=int, default=384)
    _ = parser.add_argument("--layers", type=int, default=3)
    _ = parser.add_argument("--conv-kernel", type=int, default=5)
    _ = parser.add_argument("--delay-ms", type=int, default=80, help="how far the face may trail the voice")
    _ = parser.add_argument("--check-every", type=int, default=1000)
    _ = parser.add_argument("--seed", type=int, default=1)
    _ = parser.add_argument("--val-speakers", default=",".join(DEV_SPEAKERS))
    _ = parser.add_argument("--test-speakers", default=",".join(TEST_SPEAKERS))
    _ = parser.add_argument("--teachers", type=Path, nargs="*", default=[])
    _ = parser.add_argument("--init", type=Path, default=None)
    _ = parser.add_argument("--distill-weight", type=float, default=0.40)
    _ = parser.add_argument("--clean-teacher", action="store_true")
    _ = parser.add_argument("--no-aux", action="store_true")
    _ = parser.add_argument("--bf16", action="store_true")
    _ = parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (
        int(args.steps) < 1
        or int(args.batch) < 1
        or int(args.hidden) < 1
        or int(args.layers) < 1
        or int(args.conv_kernel) < 2
        or int(args.check_every) < 1
        or int(args.delay_ms) < 0
        or float(args.rate) <= 0.0
        or not 0.0 <= float(args.distill_weight) <= 1.0
    ):
        parser.error("training hyperparameters are out of valid bounds")
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_all(int(args.seed))
    device = torch.device(str(args.device))
    lookahead = round(int(args.delay_ms) * FACE_RATE / 1000)
    val_speakers = _parse_speakers(str(args.val_speakers))
    test_speakers = _parse_speakers(str(args.test_speakers))
    split = load_beat(Path(args.data), val_speakers, lookahead, test_speakers, args.textgrids)
    if not split.train:
        raise SystemExit("no BEAT clips left for training")
    keep_scale = False
    if args.init is not None:
        loaded = load_teachers([Path(args.init)], device)[0]
        model = SpeechFace(loaded.shape).to(device)
        _ = model.load_state_dict(loaded.state_dict())
        keep_scale = True
        LOG.info("initialized from %s (hidden=%d, k=%d)", args.init, loaded.shape.hidden, loaded.shape.conv_kernel)
    else:
        shape = ModelShape(int(args.hidden), int(args.layers), len(OUTPUT_COLUMNS), conv_kernel=int(args.conv_kernel))
        model = SpeechFace(shape).to(device)
    teachers = load_teachers(list(args.teachers), device) if args.teachers else []
    if teachers:
        LOG.info("distilling from %d teacher checkpoints (weight %.2f)", len(teachers), float(args.distill_weight))
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = str(args.name)
    score = fit(model, split, args, device, teachers, out_dir / f"{name}.pt", val_speakers, test_speakers, keep_scale)
    report(score, "validation" if split.held_out else "final")

    test_score = evaluate(model, split.test, device) if split.test else None
    if test_score is not None:
        report(test_score, "untouched test")

    score_for_export = test_score if (test_score is not None and not split.held_out) else score
    meta = score_metadata(score_for_export)
    _save_checkpoint(
        out_dir / f"{name}.pt",
        model,
        model.state_dict(),
        meta.supported,
        meta.scores,
        val_speakers,
        test_speakers,
    )
    write_model(out_dir / f"{name}.sftm", model, ExportInfo(name, int(args.delay_ms), meta.supported, meta.scores))
    ref_clips = split.test or split.held_out or split.train
    if ref_clips:
        sample = max(ref_clips, key=lambda clip: int(clip.valid.sum()))
        write_reference(out_dir / f"{name}.reference", model, sample.audio[: REFERENCE_S * SAMPLE_RATE])
    LOG.info("saved %s/%s.sftm (%d of %d channels enabled)", out_dir, name, sum(meta.supported), len(meta.supported))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
