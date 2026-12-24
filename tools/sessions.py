from __future__ import annotations

import json
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from audio_sync import SYNC_HEADER, SYNC_MAGIC, SYNC_VERSION
from clips import EXPRESSION_COUNT, FACE_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME, Clip
from session_format import FACE_STATE_BYTES, FRAMES_HEADER, FRAMES_VERSION, MAGIC

SPEAKER = "me"
FACE_VALID = 1
HOLD_AFTER_S = 0.1
STALE_AFTER_S = 1.5
STILL_WRITING_S = 120.0
FRAME = np.dtype(
    [
        ("ticks", "<i8"),
        ("flags", "u1"),
        ("pad", "V3"),
        ("weights", "<f4", (EXPRESSION_COUNT,)),
        ("rest", f"V{FACE_STATE_BYTES - 4 - 4 * EXPRESSION_COUNT}"),
    ]
)
SYNC = np.dtype([("samples", "<i8"), ("ticks", "<i8"), ("gap", "<i4")])


class SessionError(Exception):
    pass


@dataclass(frozen=True)
class FaceRecording:
    records: np.ndarray
    frequency: int
    start: int
    audio_start: int


@dataclass(frozen=True)
class AudioClock:
    offset_s: float
    slope: float
    gaps: np.ndarray


def read_audio(path: Path) -> np.ndarray:
    try:
        with wave.open(str(path), "rb") as reader:
            if (reader.getframerate(), reader.getnchannels(), reader.getsampwidth()) != (SAMPLE_RATE, 1, 2):
                raise SessionError(f"{path} is not 16 kHz mono 16-bit")
            return np.frombuffer(reader.readframes(reader.getnframes()), dtype="<i2").astype(np.int16)
    except (OSError, EOFError, wave.Error) as error:
        raise SessionError(f"cannot read {path}: {error}") from error


def read_frames(path: Path) -> FaceRecording:
    data = path.read_bytes() if path.exists() else b""
    if len(data) < FRAMES_HEADER.size:
        raise SessionError(f"{path} is missing or cut short")
    magic, version, state_bytes, header_bytes, frequency, start, audio_start = FRAMES_HEADER.unpack_from(data)
    if (
        magic != MAGIC
        or version != FRAMES_VERSION
        or state_bytes != FACE_STATE_BYTES
        or header_bytes != FRAMES_HEADER.size
        or frequency <= 0
    ):
        raise SessionError(f"{path} has an unknown format")
    count = (len(data) - header_bytes) // FRAME.itemsize
    return FaceRecording(np.frombuffer(data, FRAME, count, header_bytes), frequency, start, audio_start)


def read_audio_clock(directory: Path, face: FaceRecording) -> AudioClock:
    path = directory / "audio_sync.bin"
    fallback = AudioClock((face.audio_start - face.start) / face.frequency, 1.0, np.empty((0, 2), np.int64))
    if not path.exists():
        return fallback
    data = path.read_bytes()
    if len(data) < SYNC_HEADER.size:
        return fallback
    magic, version, rate, header_bytes, frequency, _session_start = SYNC_HEADER.unpack_from(data)
    if (
        magic != SYNC_MAGIC
        or version != SYNC_VERSION
        or rate != SAMPLE_RATE
        or header_bytes != SYNC_HEADER.size
        or frequency <= 0
    ):
        return fallback
    count = (len(data) - header_bytes) // SYNC.itemsize
    records = np.frombuffer(data, SYNC, count, header_bytes)
    if count < 2:
        return fallback
    heard = records["samples"] / SAMPLE_RATE
    clock = (records["ticks"] - face.start) / face.frequency
    slope, offset = np.polyfit(heard, clock, 1) if np.ptp(heard) > 10.0 else (1.0, float(np.mean(clock - heard)))
    filled = records[records["gap"] > 0]
    blocks = np.diff(records["samples"], prepend=0)[records["gap"] > 0]
    ends = filled["samples"] - (blocks - filled["gap"])
    return AudioClock(float(offset), float(slope), np.stack([ends - filled["gap"], ends], axis=1))


def load_session(directory: Path) -> Clip:
    audio = read_audio(directory / "audio.wav")
    recording = read_frames(directory / "frames.bin")
    records = recording.records
    frames = len(audio) // SAMPLES_PER_FRAME
    if frames == 0 or len(records) < 2:
        raise SessionError(f"{directory} has no paired audio and face data")
    audio_clock = read_audio_clock(directory, recording)

    clock = audio_clock.offset_s + audio_clock.slope * (np.arange(frames) + 1) / FACE_RATE
    seen = records["ticks"] / recording.frequency
    after = np.clip(np.searchsorted(seen, clock, side="right"), 1, len(seen) - 1)
    before = after - 1
    span = seen[after] - seen[before]
    blend = np.clip((clock - seen[before]) / np.maximum(span, 1e-6), 0.0, 1.0)
    blend[span > HOLD_AFTER_S] = 0.0
    weights = records["weights"]
    face = weights[before] + (weights[after] - weights[before]) * blend[:, None].astype(np.float32)

    tracked = (records["flags"] & FACE_VALID) != 0
    valid = tracked[before] & tracked[after] & (span < STALE_AFTER_S) & (clock >= seen[0]) & (clock <= seen[-1])
    for first, last in audio_clock.gaps:
        start_frame = max(0, int(first) // SAMPLES_PER_FRAME)
        end_frame = max(0, int(last) // SAMPLES_PER_FRAME + 1)
        if end_frame > start_frame:
            valid[start_frame:end_frame] = False
    valid &= np.isfinite(face).all(axis=1)
    face = np.clip(np.nan_to_num(face), 0.0, 1.0).astype(np.float32)
    channels = np.ones(EXPRESSION_COUNT, np.bool_)
    return Clip(SPEAKER, audio[: frames * SAMPLES_PER_FRAME], face, valid, channels)


def usable_sessions(root: Path) -> list[Path]:
    found: list[Path] = []
    for summary in sorted(root.glob("*/session.json")):
        try:
            status = json.loads(summary.read_text(encoding="utf-8")).get("status")
            idle_s = time.time() - (summary.parent / "frames.bin").stat().st_mtime
        except (OSError, ValueError):
            continue
        if status == "complete" or idle_s > STILL_WRITING_S:
            found.append(summary.parent)
    return found
