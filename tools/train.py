from __future__ import annotations

import argparse
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from clips import FACE_RATE, SAMPLE_RATE, Clip
from dataset import OUTPUT_COLUMNS, Batch, Split, Windows, augment, load_beat
from export import ExportInfo, write_model, write_reference
from expressions import MOUTH_CHANNELS
from model import MEL_BANDS, ModelShape, SpeechFace
from output import atomic_output
from torch import Tensor
from torch_ops import backward, seed_all, step_optimiser

LOG = logging.getLogger(__name__)
ROOT = Path(__file__).parent.parent
MODELS = ROOT / "data" / "models"
HELD_OUT_SPEAKERS = ("beat-5", "beat-12", "beat-20", "beat-28")
WINDOW_FRAMES = 8 * FACE_RATE
WARMUP_FRAMES = FACE_RATE // 2
REFERENCE_S = 20
SUPPORTED_CORRELATION = 0.2
MOVES_AT_LEAST = 0.005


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


def agreement(predicted: Tensor, actual: Tensor, weight: Tensor) -> Tensor:
    total = weight.sum((0, 1)).clamp_min(1.0)
    mean_p = (predicted * weight).sum((0, 1)) / total
    mean_a = (actual * weight).sum((0, 1)) / total
    spread_p = ((predicted - mean_p).square() * weight).sum((0, 1)) / total
    spread_a = ((actual - mean_a).square() * weight).sum((0, 1)) / total
    shared = ((predicted - mean_p) * (actual - mean_a) * weight).sum((0, 1)) / total
    return 2.0 * shared / (spread_p + spread_a + (mean_p - mean_a).square() + 1e-6)


def loss_of(predicted: Tensor, batch: Batch, spread: Tensor) -> Tensor:
    predicted = predicted[:, WARMUP_FRAMES:] / spread
    actual = batch.face[:, WARMUP_FRAMES:] / spread
    weight = batch.weight[:, WARMUP_FRAMES:]
    total = weight.sum().clamp_min(1.0)
    position = (torch.nn.functional.smooth_l1_loss(predicted, actual, reduction="none") * weight).sum() / total
    steps = weight[:, 1:] * weight[:, :-1]
    speed = torch.nn.functional.smooth_l1_loss(predicted.diff(dim=1), actual.diff(dim=1), reduction="none")
    known = weight.sum((0, 1)) > 0
    if not bool(known.any()):
        return position
    concordance = agreement(predicted, actual, weight)[known].mean()
    return position + 1.5 * (speed * steps).sum() / total + (1.0 - concordance)


@torch.no_grad()
def evaluate(model: SpeechFace, clips: list[Clip], device: torch.device) -> Score:
    _ = model.eval()
    sums = torch.zeros(4, len(OUTPUT_COLUMNS), device=device)
    for clip in clips:
        audio = torch.as_tensor(clip.audio, device=device).float()[None] / 32768.0
        valid = torch.as_tensor(clip.valid, device=device)
        if int(valid.sum().item()) < FACE_RATE:
            continue
        predicted = model(audio)[0][valid].clamp(0.0, 1.0)
        actual = torch.as_tensor(clip.face[:, OUTPUT_COLUMNS], device=device)[valid]
        centred_p, centred_a = predicted - predicted.mean(0), actual - actual.mean(0)
        size_p, size_a = centred_p.square().mean(0).sqrt(), centred_a.square().mean(0).sqrt()
        share = (size_a > MOVES_AT_LEAST).float() * valid.sum()
        shared = (centred_p * centred_a).mean(0)
        offset = (predicted.mean(0) - actual.mean(0)).square()
        sums[0] += share * shared / (size_p * size_a + 1e-6)
        sums[1] += share * 2.0 * shared / (size_p.square() + size_a.square() + offset + 1e-9)
        sums[2] += share * size_p / size_a.clamp_min(1e-6)
        sums[3] += share
    _ = model.train()
    frames = sums[3].clamp_min(1.0)
    return Score(sums[0] / frames, sums[1] / frames, sums[2] / frames, sums[3] > 0)


def set_feature_scale(model: SpeechFace, windows: Windows) -> None:
    with torch.no_grad():
        columns = torch.cat([model.features(augment(windows.draw(32)).audio).reshape(-1, MEL_BANDS) for _ in range(8)])
        _ = model.get_buffer("mean").copy_(columns.mean(0))
        _ = model.get_buffer("scale").copy_(1.0 / columns.std(0).clamp_min(1e-3))


def snapshot(model: SpeechFace) -> dict[str, Tensor]:
    return {name: value.detach().clone() for name, value in model.state_dict().items()}


def fit(model: SpeechFace, split: Split, args: argparse.Namespace, device: torch.device) -> Score:
    windows = Windows(split.train, WINDOW_FRAMES, device, int(args.seed))
    set_feature_scale(model, windows)
    spread = windows.spread()
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(args.rate), weight_decay=0.02)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimiser,
        float(args.rate),
        total_steps=int(args.steps),
        pct_start=0.08,
    )
    best_score, best_state = evaluate(model, split.held_out, device), snapshot(model)
    LOG.info("start: score %.3f", best_score.overall())
    started = time.monotonic()
    for step in range(1, int(args.steps) + 1):
        batch = augment(windows.draw(int(args.batch)))
        loss = loss_of(model(batch.audio), batch, spread)
        optimiser.zero_grad(set_to_none=True)
        backward(loss)
        _ = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        step_optimiser(optimiser)
        schedule.step()
        if step % int(args.check_every) == 0 or step == int(args.steps):
            score = evaluate(model, split.held_out, device)
            correlation = float(score.correlation[score.moves].mean())
            LOG.info(
                "step %d loss %.3f score %.3f correlation %.3f (%.0f s)",
                step,
                loss.item(),
                score.overall(),
                correlation,
                time.monotonic() - started,
            )
            if score.overall() > best_score.overall():
                best_score, best_state = score, snapshot(model)
    _ = model.load_state_dict(best_state)
    return best_score


def report(score: Score) -> None:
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the universal BEAT voice-to-face model.")
    _ = parser.add_argument("--data", type=Path, default=ROOT / "data" / "beat")
    _ = parser.add_argument("--output", type=Path, default=MODELS)
    _ = parser.add_argument("--steps", type=int, default=12000)
    _ = parser.add_argument("--rate", type=float, default=2e-3)
    _ = parser.add_argument("--batch", type=int, default=64)
    _ = parser.add_argument("--hidden", type=int, default=256)
    _ = parser.add_argument("--layers", type=int, default=2)
    _ = parser.add_argument("--delay-ms", type=int, default=80, help="how far the face may trail the voice")
    _ = parser.add_argument("--check-every", type=int, default=1000)
    _ = parser.add_argument("--seed", type=int, default=1)
    _ = parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if (
        int(args.steps) < 1
        or int(args.batch) < 1
        or int(args.hidden) < 1
        or int(args.layers) < 1
        or int(args.check_every) < 1
        or int(args.delay_ms) < 0
        or float(args.rate) <= 0.0
    ):
        parser.error("training hyperparameters must be positive (and --delay-ms cannot be negative)")
    return args


def main() -> int:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    seed_all(int(args.seed))
    device = torch.device(str(args.device))
    lookahead = round(int(args.delay_ms) * FACE_RATE / 1000)
    split = load_beat(Path(args.data), HELD_OUT_SPEAKERS, lookahead)
    if not split.held_out:
        raise SystemExit("nothing left to test on")

    shape = ModelShape(int(args.hidden), int(args.layers), len(MOUTH_CHANNELS))
    model = SpeechFace(shape).to(device)
    score = fit(model, split, args, device)
    report(score)
    model = model.cpu()
    info = ExportInfo(
        "base",
        int(args.delay_ms),
        [bool(value) for value in score.supported().cpu()],
        [round(float(value), 3) for value in score.correlation.cpu()],
    )
    output_dir = Path(args.output)
    with atomic_output(output_dir / "base.pt") as stream:
        torch.save({"shape": asdict(shape), "state": model.state_dict()}, stream)
    write_model(output_dir / "base.sftm", model, info)
    longest = max(split.held_out, key=lambda clip: int(clip.valid.sum()))
    write_reference(output_dir / "base.reference", model, longest.audio[: REFERENCE_S * SAMPLE_RATE])
    LOG.info("wrote %s", output_dir / "base.sftm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
