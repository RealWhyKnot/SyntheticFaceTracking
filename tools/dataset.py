from __future__ import annotations

import logging
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from align import face_delays, lag_curve, shift_face
from augment import augment_waveforms
from clips import FACE_RATE, SAMPLES_PER_FRAME, Clip, FloatArray, load_clip
from expressions import MOUTH_COLUMNS
from numpy.typing import NDArray
from phonemes import frame_phones
from sessions import SessionError, load_session, usable_sessions
from torch import Tensor

LOG = logging.getLogger(__name__)
OUTPUT_COLUMNS = list(MOUTH_COLUMNS)
DEV_SPEAKERS = ("beat-5", "beat-7", "beat-11", "beat-20")
TEST_SPEAKERS = ("beat-4", "beat-12", "beat-21", "beat-28")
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
    test: list[Clip] | None = None


@dataclass
class Batch:
    audio: Tensor
    face: Tensor
    weight: Tensor
    phones: Tensor | None = None
    emotion: Tensor | None = None
    clean_audio: Tensor | None = None
    is_silent: Tensor | None = None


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


def _attach_phones(clips: list[Clip], textgrids_dir: Path, lookahead: int) -> int:
    if not textgrids_dir.is_dir():
        return 0
    matched = 0

    def load_one(clip: Clip) -> Clip:
        if not clip.stem:
            return clip
        path = textgrids_dir / f"{clip.stem}.TextGrid"
        if not path.is_file():
            return clip
        return replace(clip, phones=frame_phones(path, len(clip.face), lookahead))

    with ThreadPoolExecutor(max_workers=12) as pool:
        updated = list(pool.map(load_one, clips))
    for index, clip in enumerate(updated):
        clips[index] = clip
        if clip.phones is not None:
            matched += 1
    return matched


def load_beat(
    root: Path,
    held_out: Iterable[str],
    lookahead: int,
    test_speakers: Iterable[str] = (),
    textgrids_dir: Path | None = None,
) -> Split:
    paths = sorted(root.glob("*.npz"))
    if not paths:
        raise SystemExit(f"no clips in {root}, run fetch_beat.py first")
    with ThreadPoolExecutor(max_workers=12) as pool:
        clips = [clip for clip in pool.map(load_clip, paths) if clip.valid.mean() > MIN_VALID_SHARE]
    aligned = align_clips(clips, lookahead)
    clips = aligned.clips
    LOG.info("%d clips, face delay median %.0f ms", len(clips), aligned.median_delay_ms())
    tg_dir = textgrids_dir if textgrids_dir is not None else root / "textgrids"
    matched_tg = _attach_phones(clips, tg_dir, lookahead)
    if matched_tg:
        LOG.info("loaded phoneme labels for %d/%d clips", matched_tg, len(clips))
    subtract_rest_pose(clips)
    val_set = set(held_out)
    test_set = set(test_speakers) - val_set
    train = [clip for clip in clips if clip.speaker not in val_set and clip.speaker not in test_set]
    val = [clip for clip in clips if clip.speaker in val_set]
    test = [clip for clip in clips if clip.speaker in test_set] if test_set else None
    normalise_speaker_reach(train)
    return Split(train, val, test)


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
        self.audio = np.concatenate([clip.audio for clip in usable])
        self.face = np.concatenate([clip.face[:, OUTPUT_COLUMNS].astype(np.float16) for clip in usable])
        self.valid = np.concatenate([clip.valid for clip in usable])
        self.channels = np.stack([clip.channels[OUTPUT_COLUMNS] for clip in usable])
        self.has_phones = any(clip.phones is not None for clip in usable)
        self.phones = (
            np.concatenate(
                [
                    clip.phones if clip.phones is not None else np.zeros(len(clip.face), dtype=np.int16)
                    for clip in usable
                ]
            )
            if self.has_phones
            else None
        )
        self.emotions = np.array([clip.emotion for clip in usable], dtype=np.int64)
        lengths = np.array([len(clip.face) for clip in usable])
        self.first = np.concatenate([[0], np.cumsum(lengths)[:-1]])
        self.room = lengths - frames
        speakers = np.array([clip.speaker for clip in usable])
        share = np.zeros(len(usable))
        for speaker in np.unique(speakers):
            mine = speakers == speaker
            share[mine] = self.room[mine] / self.room[mine].sum()
        self.share = share / share.sum()
        self._buf_size = 0
        self._audio_buf = np.empty((0, 0), dtype=np.int16)
        self._face_buf = np.empty((0, 0, 0), dtype=np.float16)
        self._valid_buf = np.empty((0, 0), dtype=np.bool_)
        self._phones_buf: NDArray[np.int16] | None = None

    def spread(self) -> Tensor:
        return torch.as_tensor(self.face[self.valid], dtype=torch.float32).std(dim=0).clamp_min(0.01).to(self.device)

    def draw(self, size: int) -> Batch:
        picks = self.random.choice(len(self.share), size, p=self.share)
        starts = self.first[picks] + (self.random.random(size) * (self.room[picks] + 1)).astype(np.int64)
        sample_len = self.frames * SAMPLES_PER_FRAME
        if size != self._buf_size:
            self._buf_size = size
            self._audio_buf = np.empty((size, sample_len), dtype=np.int16)
            self._face_buf = np.empty((size, self.frames, len(OUTPUT_COLUMNS)), dtype=np.float16)
            self._valid_buf = np.empty((size, self.frames), dtype=np.bool_)
            self._phones_buf = np.empty((size, self.frames), dtype=np.int16) if self.phones is not None else None
        for index, start in enumerate(starts):
            offset = int(start)
            audio_offset = offset * SAMPLES_PER_FRAME
            self._audio_buf[index] = self.audio[audio_offset : audio_offset + sample_len]
            self._face_buf[index] = self.face[offset : offset + self.frames]
            self._valid_buf[index] = self.valid[offset : offset + self.frames]
            if self._phones_buf is not None and self.phones is not None:
                self._phones_buf[index] = self.phones[offset : offset + self.frames]
        weight_buf = self._valid_buf[:, :, None] & self.channels[picks][:, None, :]
        phones = (
            torch.as_tensor(self._phones_buf).to(self.device, dtype=torch.long)
            if self._phones_buf is not None
            else None
        )
        emotion = torch.as_tensor(self.emotions[picks]).to(self.device, dtype=torch.long)
        return Batch(
            torch.as_tensor(self._audio_buf).to(self.device).float() / 32768.0,
            torch.as_tensor(self._face_buf).to(self.device).float(),
            torch.as_tensor(weight_buf).to(self.device).float(),
            phones=phones,
            emotion=emotion,
        )


def augment(batch: Batch, mic_corrupt: bool = True) -> Batch:
    out = augment_waveforms(batch.audio, batch.face, batch.weight, batch.phones, mic_corrupt=mic_corrupt)
    return Batch(
        audio=out.noisy_audio,
        face=out.face,
        weight=out.weight,
        phones=out.phones,
        emotion=batch.emotion,
        clean_audio=out.clean_audio,
        is_silent=out.is_silent,
    )
