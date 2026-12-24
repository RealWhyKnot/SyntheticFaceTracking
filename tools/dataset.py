from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from align import face_delays, lag_curve, shift_face
from clips import FACE_RATE, SAMPLES_PER_FRAME, Clip, FloatArray, load_clip
from expressions import MOUTH_COLUMNS
from sessions import SessionError, load_session, usable_sessions
from torch import Tensor

LOG = logging.getLogger(__name__)
OUTPUT_COLUMNS = list(MOUTH_COLUMNS)
HOLDOUT_BLOCK_S = 60
HOLDOUT_EVERY = 8
MIN_VALID_SHARE = 0.5
MIN_SPEAKER_GAIN = 0.5
MAX_SPEAKER_GAIN = 2.0
WARMUP_FRAMES = FACE_RATE // 2


@dataclass
class Aligned:
    clips: list[Clip]
    delays: list[int]

    def median_delay_ms(self) -> float:
        return float(np.median(self.delays)) * 1000.0 / FACE_RATE if self.delays else 0.0


@dataclass
class Split:
    train: list[Clip]
    held_out: list[Clip]


@dataclass
class Batch:
    audio: Tensor
    face: Tensor
    weight: Tensor


def align_clips(clips: list[Clip], lookahead: int) -> Aligned:
    with ThreadPoolExecutor(max_workers=12) as pool:
        curves: list[FloatArray | None] = list(pool.map(lag_curve, clips))
    delays = face_delays(clips, curves)
    measured = [curve is not None for curve in curves]
    speakers = {clip.speaker for clip, known in zip(clips, measured, strict=True) if known}
    kept = [
        shift_face(clip, delay - lookahead)
        for clip, delay in zip(clips, delays, strict=True)
        if clip.speaker in speakers
    ]
    return Aligned(kept, [delay for clip, delay in zip(clips, delays, strict=True) if clip.speaker in speakers])


def subtract_rest_pose(clips: list[Clip]) -> None:
    by_speaker: dict[str, list[Clip]] = {}
    for clip in clips:
        by_speaker.setdefault(clip.speaker, []).append(clip)
    for own in by_speaker.values():
        rows = np.concatenate([clip.face[clip.valid] for clip in own], axis=0)
        rest = np.percentile(rows, 5, axis=0).astype(np.float32)
        for clip in own:
            clip.face = np.maximum(clip.face - rest, 0.0).astype(np.float32)


def normalise_speaker_reach(clips: list[Clip]) -> None:
    by_speaker: dict[str, list[Clip]] = {}
    for clip in clips:
        by_speaker.setdefault(clip.speaker, []).append(clip)
    if len(by_speaker) < 2:
        return
    speaker_reach: dict[str, FloatArray] = {}
    for speaker, own in by_speaker.items():
        rows = np.concatenate([clip.face[clip.valid] for clip in own], axis=0)
        speaker_reach[speaker] = np.percentile(rows, 95, axis=0).astype(np.float32)
    population = np.median(np.stack(list(speaker_reach.values()), axis=0), axis=0).astype(np.float32)
    for speaker, own in by_speaker.items():
        gain = np.clip(
            population / np.maximum(speaker_reach[speaker], 0.02),
            MIN_SPEAKER_GAIN,
            MAX_SPEAKER_GAIN,
        ).astype(np.float32)
        for clip in own:
            clip.face = np.clip(clip.face * gain, 0.0, 1.0).astype(np.float32)


def load_beat(root: Path, held_out: Iterable[str], lookahead: int) -> Split:
    paths = sorted(root.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no clips in {root}, run fetch_beat.py first")
    with ThreadPoolExecutor(max_workers=12) as pool:
        clips = [clip for clip in pool.map(load_clip, paths) if clip.valid.mean() > MIN_VALID_SHARE]
    aligned = align_clips(clips, lookahead)
    clips = aligned.clips
    LOG.info("%d clips, face delay median %.0f ms", len(clips), aligned.median_delay_ms())
    subtract_rest_pose(clips)
    unseen = set(held_out)
    train = [clip for clip in clips if clip.speaker not in unseen]
    val = [clip for clip in clips if clip.speaker in unseen]
    normalise_speaker_reach(train)
    return Split(train, val)


def split_minutes(clip: Clip) -> Split:
    block = np.arange(len(clip.face)) // (HOLDOUT_BLOCK_S * FACE_RATE)
    test = block % HOLDOUT_EVERY == HOLDOUT_EVERY - 1
    margin = np.convolve(test, np.ones(2 * FACE_RATE + 1), mode="same") > 0
    return Split([replace(clip, valid=clip.valid & ~margin)], [replace(clip, valid=clip.valid & test)])


def load_sessions(root: Path, lookahead: int) -> Split:
    clips: list[Clip] = []
    for directory in usable_sessions(root):
        try:
            clips.append(load_session(directory))
        except SessionError as error:
            LOG.warning("skipping %s: %s", directory.name, error)
    if not clips:
        raise SystemExit(f"no usable sessions in {root}. Record some first with run_recorder.ps1")
    aligned = align_clips(clips, lookahead)
    clips = aligned.clips
    if not clips:
        raise SystemExit("the audio and face data in these sessions show no speech to line up")
    hours = sum(int(clip.valid.sum()) for clip in clips) / FACE_RATE / 3600
    LOG.info("%d sessions, %.2f h usable, face delay %.0f ms", len(clips), hours, aligned.median_delay_ms())
    pairs = [split_minutes(clip) for clip in clips]
    return Split(
        [clip for pair in pairs for clip in pair.train],
        [clip for pair in pairs for clip in pair.held_out if clip.valid.any()],
    )


class Windows:
    def __init__(self, clips: list[Clip], frames: int, device: torch.device, seed: int) -> None:
        super().__init__()
        usable = [clip for clip in clips if len(clip.face) > frames and clip.valid.any()]
        if not usable:
            raise SystemExit(f"no recording is longer than {frames / FACE_RATE:.0f} seconds")
        self.frames = frames
        self.device = device
        self.random = np.random.default_rng(seed)
        self.audio = torch.as_tensor(np.concatenate([clip.audio for clip in usable]))
        self.face = torch.as_tensor(
            np.concatenate([clip.face[:, OUTPUT_COLUMNS].astype(np.float16) for clip in usable])
        )
        self.valid = torch.as_tensor(np.concatenate([clip.valid for clip in usable]))
        self.channels = torch.as_tensor(np.stack([clip.channels[OUTPUT_COLUMNS] for clip in usable]))
        lengths = np.array([len(clip.face) for clip in usable])
        self.first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.room = lengths - frames
        speakers = np.array([clip.speaker for clip in usable])
        share = np.zeros(len(usable))
        for speaker in np.unique(speakers):
            mine = speakers == speaker
            share[mine] = self.room[mine] / self.room[mine].sum()
        self.share = share / share.sum()

    def spread(self) -> Tensor:
        return self.face[self.valid].float().std(dim=0).clamp_min(0.01).to(self.device)

    def draw(self, size: int) -> Batch:
        picks = self.random.choice(len(self.share), size, p=self.share)
        starts = self.first[picks] + (self.random.random(size) * (self.room[picks] + 1)).astype(np.int64)
        rows = torch.as_tensor(starts)[:, None] + torch.arange(self.frames)
        samples = torch.as_tensor(starts * SAMPLES_PER_FRAME)[:, None] + torch.arange(self.frames * SAMPLES_PER_FRAME)
        weight = self.valid[rows][:, :, None] & self.channels[torch.as_tensor(picks)][:, None, :]
        return Batch(
            self.audio[samples].to(self.device).float() / 32768.0,
            self.face[rows].to(self.device).float(),
            weight.to(self.device).float(),
        )


def augment(batch: Batch) -> Batch:
    audio, face, weight = batch.audio, batch.face, batch.weight
    size, count = audio.shape
    frames = count // SAMPLES_PER_FRAME
    device = audio.device
    blocks = audio.reshape(size, frames, SAMPLES_PER_FRAME)
    level = blocks.square().mean(-1).sqrt()

    voiced = torch.quantile(level, 0.90, dim=1, keepdim=True)
    has_voice = voiced > 0.005
    wanted = 10.0 ** ((torch.rand(size, 1, device=device) * 28.0 - 40.0) / 20.0)
    gain = torch.where(has_voice, wanted / voiced.clamp_min(1e-4), torch.ones_like(voiced))
    blocks = blocks * gain[:, :, None]

    gate = torch.quantile(level * gain, 0.30, dim=1, keepdim=True)
    gated = torch.rand(size, 1, device=device) < 0.40
    blocks = torch.where((gated & (level * gain < gate))[:, :, None], 0.0, blocks)
    audio = blocks.reshape(size, count)

    tilt = (torch.rand(size, 1, device=device) - 0.5) * 0.8
    audio = audio + tilt * torch.nn.functional.pad(audio[:, :-1], (1, 0))

    noise_db = -(torch.rand(size, 1, device=device) * 35.0 + 12.0)
    noisy = (torch.rand(size, 1, device=device) < 0.50).float()
    raw_noise = torch.randn_like(audio)
    pink = (raw_noise + torch.nn.functional.pad(raw_noise[:, :-1], (1, 0))) * 0.707
    use_pink = (torch.rand(size, 1, device=device) < 0.5).float()
    noise = use_pink * pink + (1.0 - use_pink) * raw_noise
    audio = audio + noisy * noise * wanted * 10.0 ** (noise_db / 20.0)

    silent_roll = torch.rand(size, 1, device=device)
    is_silent = silent_roll < 0.06
    is_zero = silent_roll < 0.02
    is_white = (silent_roll >= 0.02) & (silent_roll < 0.04)
    hum_amp = torch.where(
        is_zero,
        torch.zeros_like(silent_roll),
        10.0 ** ((torch.rand(size, 1, device=device) * 35.0 - 75.0) / 20.0),
    )
    room_raw = torch.randn_like(audio)
    room_pink = (room_raw + torch.nn.functional.pad(room_raw[:, :-1], (1, 0))) * 0.707
    silent_audio = torch.where(is_white, room_raw, room_pink) * hum_amp
    audio = torch.where(is_silent, silent_audio, audio)
    silent_frames = is_silent[:, :, None]
    face = torch.where(silent_frames, torch.zeros_like(face), face)
    weight = torch.where(silent_frames, torch.ones_like(weight), weight)

    if frames > WARMUP_FRAMES + 90:
        do_mute = (~is_silent) & (torch.rand(size, 1, device=device) < 0.08)
        grid = torch.arange(frames, device=device)[None, :]
        start = torch.randint(WARMUP_FRAMES, frames - 90, (size, 1), device=device)
        span = torch.randint(50, min(120, frames - WARMUP_FRAMES), (size, 1), device=device)
        in_mute = do_mute & (grid >= start) & (grid < start + span)
        in_release = do_mute & (grid >= start) & (grid < start + 15)
        in_zero = do_mute & (grid >= start + 15) & (grid < start + span)
        audio = torch.where(in_mute.repeat_interleave(SAMPLES_PER_FRAME, dim=1), torch.zeros_like(audio), audio)
        face = torch.where(in_zero[:, :, None], torch.zeros_like(face), face)
        weight = torch.where(in_release[:, :, None], torch.zeros_like(weight), weight)
        weight = torch.where(in_zero[:, :, None], torch.ones_like(weight), weight)

    return Batch(audio.clamp(-1.0, 1.0), face, weight)
