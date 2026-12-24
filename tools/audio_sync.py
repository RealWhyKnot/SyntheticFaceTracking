from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

SYNC_MAGIC = b"SFAS"
SYNC_VERSION = 1
SYNC_HEADER = struct.Struct("<4siiiqq")
SYNC_RECORD = struct.Struct("<qqi")


class SyncFileError(Exception):
    pass


@dataclass
class AudioSync:
    sample_rate: int
    frequency: int
    session_start_ticks: int
    callbacks: int
    total_samples: int
    gap_count: int
    gap_samples: int
    drift_ppm: float
    max_residual_ms: float
    end_offset_ms: float
    truncated_bytes: int
    monotonic: bool

    @property
    def gap_ms(self) -> float:
        return self.gap_samples * 1000.0 / self.sample_rate if self.sample_rate else 0.0


@dataclass
class LineFit:
    drift_ppm: float
    max_residual_ms: float
    end_offset_ms: float


def fit_clock(audio_s: list[float], clock_s: list[float]) -> LineFit:
    count = len(audio_s)
    if count < 2:
        return LineFit(0.0, 0.0, 0.0)
    mean_x = sum(audio_s) / count
    mean_y = sum(clock_s) / count
    var_x = sum((audio - mean_x) ** 2 for audio in audio_s)
    if var_x <= 0.0:
        return LineFit(0.0, 0.0, 0.0)
    slope = sum((audio - mean_x) * (clock - mean_y) for audio, clock in zip(audio_s, clock_s, strict=True)) / var_x
    intercept = mean_y - slope * mean_x
    residual = max(abs(clock - (intercept + slope * audio)) for audio, clock in zip(audio_s, clock_s, strict=True))
    end_offset = (clock_s[-1] - clock_s[0]) - (audio_s[-1] - audio_s[0])
    return LineFit((slope - 1.0) * 1e6, residual * 1000.0, end_offset * 1000.0)


def read_audio_sync(path: Path) -> AudioSync:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise SyncFileError(f"cannot read {path.name}: {error}") from error
    if len(data) < SYNC_HEADER.size:
        raise SyncFileError(f"{path.name} is shorter than its {SYNC_HEADER.size} byte header")
    magic, version, rate, header_bytes, frequency, start = SYNC_HEADER.unpack_from(data)
    if magic != SYNC_MAGIC:
        raise SyncFileError(f"{path.name} has magic {magic!r}, expected {SYNC_MAGIC!r}")
    if version != SYNC_VERSION or header_bytes != SYNC_HEADER.size or rate <= 0 or frequency <= 0:
        raise SyncFileError(
            f"{path.name} is version {version}, header {header_bytes} bytes, {rate} Hz, frequency {frequency}"
        )

    body = len(data) - header_bytes
    count = body // SYNC_RECORD.size
    end = header_bytes + count * SYNC_RECORD.size
    records = list(SYNC_RECORD.iter_unpack(memoryview(data)[header_bytes:end]))
    audio_s: list[float] = []
    clock_s: list[float] = []
    gap_count = 0
    gap_samples = 0
    monotonic = True
    previous_samples = 0
    for samples, ticks, gap in records:
        if samples <= previous_samples:
            monotonic = False
        previous_samples = samples
        if gap > 0:
            gap_count += 1
            gap_samples += gap
        audio_s.append(samples / rate)
        clock_s.append((ticks - start) / frequency)
    fit = fit_clock(audio_s, clock_s)
    return AudioSync(
        sample_rate=rate,
        frequency=frequency,
        session_start_ticks=start,
        callbacks=count,
        total_samples=records[-1][0] if records else 0,
        gap_count=gap_count,
        gap_samples=gap_samples,
        drift_ppm=fit.drift_ppm,
        max_residual_ms=fit.max_residual_ms,
        end_offset_ms=fit.end_offset_ms,
        truncated_bytes=body - count * SYNC_RECORD.size,
        monotonic=monotonic,
    )
