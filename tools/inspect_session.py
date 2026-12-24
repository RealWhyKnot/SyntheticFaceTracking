from __future__ import annotations

import argparse
import json
import math
import struct
import sys
import traceback
import wave
from array import array
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import TYPE_CHECKING, cast

from audio_sync import AudioSync, SyncFileError, read_audio_sync
from session_format import (
    EXPRESSION_COUNT,
    EXPRESSION_OFFSET,
    EXPRESSIONS,
    FACE_STATE_BYTES,
    FRAMES_HEADER,
    FRAMES_VERSION,
    JAW_DROP,
    LEFT_EYE_VALID,
    MAGIC,
    RIGHT_EYE_VALID,
    SAMPLE_RATE,
)

if TYPE_CHECKING:
    from types import TracebackType

BLOCK_SAMPLES = SAMPLE_RATE // 50
SPEECH_DBFS = -42.0
FLOOR_DBFS = -100.0
MAX_FACE_SAMPLES = 20_000
AUDIO_PROBE_EVERY_S = 10
SILENT_DBFS = -70.0
MIN_EXPRESSION_RANGE = 0.05
MAX_SYNC_ERROR_MS = 50.0
DEFAULT_SESSIONS = Path(__file__).resolve().parent.parent / "data" / "sessions"


class InspectError(Exception):
    pass


@dataclass
class FramesFile:
    face_state_bytes: int
    frequency: int
    session_start_ticks: int
    audio_start_ticks: int
    frame_count: int
    truncated_bytes: int
    first_s: float
    last_s: float
    monotonic: bool
    valid_face_frames: int
    valid_eye_frames: int
    distinct_frames: int
    max_expression_range: float
    jaw_range: float


@dataclass
class WavFile:
    sample_rate: int
    channels: int
    sample_width: int
    samples: int
    probed_blocks: int
    speech_ratio: float
    mean_dbfs: float


@dataclass
class BlockStats:
    blocks: int = 0
    speech: int = 0
    dbfs_sum: float = 0.0

    def add(self, other: BlockStats) -> None:
        self.blocks += other.blocks
        self.speech += other.speech
        self.dbfs_sum += other.dbfs_sum


@dataclass
class SessionSummary:
    status: str = "missing"
    frame_count: int = 0
    audio_samples: int = 0
    face_state_bytes: int = 0
    audio_start_ticks: int = 0
    audio_end_ticks: int = 0
    mic_device: str = "?"
    duration_s: float = 0.0
    session_start_ticks: int = 0
    last_change_ticks: int = 0
    audio_disconnect_reason: str | None = None

    def stale_tail_s(self, frequency: int) -> float | None:
        if not self.last_change_ticks or not self.session_start_ticks or frequency <= 0:
            return None
        end_ticks = self.session_start_ticks + round(self.duration_s * frequency)
        return max(0.0, (end_ticks - self.last_change_ticks) / frequency)


@dataclass
class SessionReport:
    name: str
    summary: SessionSummary
    frames: FramesFile | None = None
    audio: WavFile | None = None
    sync: AudioSync | None = None
    errors: list[str] = field(default_factory=list[str])
    warnings: list[str] = field(default_factory=list[str])

    @property
    def ok(self) -> bool:
        return not self.errors


def to_dbfs(mean_square: float) -> float:
    if mean_square <= 0.0:
        return FLOOR_DBFS
    return max(FLOOR_DBFS, 10.0 * math.log10(mean_square))


def read_frames(path: Path) -> FramesFile:
    try:
        data = path.read_bytes()
    except OSError as error:
        raise InspectError(f"cannot read {path.name}: {error}") from error
    if len(data) < FRAMES_HEADER.size:
        raise InspectError(f"{path.name} is shorter than its {FRAMES_HEADER.size} byte header")
    magic, version, state_bytes, header_bytes, frequency, start, audio_start = FRAMES_HEADER.unpack_from(data)
    if magic != MAGIC:
        raise InspectError(f"{path.name} has magic {magic!r}, expected {MAGIC!r}")
    if version != FRAMES_VERSION or header_bytes != FRAMES_HEADER.size:
        raise InspectError(f"{path.name} is version {version} with a {header_bytes} byte header, expected 1 and 40")
    if state_bytes != FACE_STATE_BYTES or frequency <= 0:
        raise InspectError(f"{path.name} has face_state_bytes {state_bytes} and frequency {frequency}")

    record = 8 + state_bytes
    body = len(data) - header_bytes
    count = body // record
    stride = max(1, count // MAX_FACE_SAMPLES)
    ticks = array("q")
    valid_face = 0
    valid_eye = 0
    distinct = 0
    previous = b""
    low = [math.inf] * EXPRESSION_COUNT
    high = [-math.inf] * EXPRESSION_COUNT
    for index in range(count):
        offset = header_bytes + index * record
        ticks.append(struct.unpack_from("<q", data, offset)[0])
        state = data[offset + 8 : offset + record]
        if state[0] & 1:
            valid_face += 1
        if state[LEFT_EYE_VALID] or state[RIGHT_EYE_VALID]:
            valid_eye += 1
        if state != previous:
            distinct += 1
            previous = state
        if index % stride == 0:
            for slot, value in enumerate(EXPRESSIONS.unpack_from(state, EXPRESSION_OFFSET)):
                if math.isfinite(value):
                    low[slot] = min(low[slot], value)
                    high[slot] = max(high[slot], value)

    ranges = [hi - lo if hi >= lo else 0.0 for lo, hi in zip(low, high, strict=True)]
    monotonic = all(earlier < later for earlier, later in pairwise(ticks))
    return FramesFile(
        face_state_bytes=state_bytes,
        frequency=frequency,
        session_start_ticks=start,
        audio_start_ticks=audio_start,
        frame_count=count,
        truncated_bytes=body - count * record,
        first_s=ticks[0] / frequency if count else 0.0,
        last_s=ticks[-1] / frequency if count else 0.0,
        monotonic=monotonic,
        valid_face_frames=valid_face,
        valid_eye_frames=valid_eye,
        distinct_frames=distinct,
        max_expression_range=max(ranges, default=0.0),
        jaw_range=ranges[JAW_DROP],
    )


def block_stats(samples: array[int]) -> BlockStats:
    blocks = len(samples) // BLOCK_SAMPLES
    speech = 0
    dbfs_sum = 0.0
    scale = 1.0 / (32768.0 * 32768.0 * BLOCK_SAMPLES)
    for block in range(blocks):
        chunk = samples[block * BLOCK_SAMPLES : (block + 1) * BLOCK_SAMPLES]
        dbfs = to_dbfs(sum(value * value for value in chunk) * scale)
        dbfs_sum += dbfs
        if dbfs > SPEECH_DBFS:
            speech += 1
    return BlockStats(blocks, speech, dbfs_sum)


def read_wav(path: Path) -> WavFile:
    try:
        with wave.open(str(path), "rb") as reader:
            rate = reader.getframerate()
            channels = reader.getnchannels()
            width = reader.getsampwidth()
            total = reader.getnframes()
            stats = BlockStats()
            if width == 2 and channels == 1 and rate > 0:
                for start in range(0, total, rate * AUDIO_PROBE_EVERY_S):
                    reader.setpos(start)
                    samples = array("h")
                    samples.frombytes(reader.readframes(rate))
                    if sys.byteorder == "big":
                        samples.byteswap()
                    stats.add(block_stats(samples))
    except (OSError, EOFError, wave.Error) as error:
        raise InspectError(f"cannot read {path.name}: {error}") from error
    return WavFile(
        sample_rate=rate,
        channels=channels,
        sample_width=width,
        samples=total,
        probed_blocks=stats.blocks,
        speech_ratio=stats.speech / stats.blocks if stats.blocks else 0.0,
        mean_dbfs=stats.dbfs_sum / stats.blocks if stats.blocks else FLOOR_DBFS,
    )


def read_summary(path: Path) -> SessionSummary:
    try:
        loaded: object = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise InspectError(f"cannot read {path.name}: {error}") from error
    if not isinstance(loaded, dict):
        raise InspectError(f"{path.name} is not a JSON object")
    entries = cast("dict[object, object]", loaded)
    values: dict[str, object] = {str(key): value for key, value in entries.items()}
    status = values.get("status")
    mic = values.get("mic_device")
    disconnect = values.get("audio_disconnect_reason")
    return SessionSummary(
        status=status if isinstance(status, str) else "unknown",
        frame_count=as_int(values.get("frame_count")),
        audio_samples=as_int(values.get("audio_samples")),
        face_state_bytes=as_int(values.get("face_state_bytes")),
        audio_start_ticks=as_int(values.get("audio_start_ticks")),
        audio_end_ticks=as_int(values.get("audio_end_ticks")),
        mic_device=mic if isinstance(mic, str) else "?",
        duration_s=as_float(values.get("duration_s")),
        session_start_ticks=as_int(values.get("session_start_ticks")),
        last_change_ticks=as_int(values.get("last_change_ticks")),
        audio_disconnect_reason=disconnect if isinstance(disconnect, str) else None,
    )


def as_int(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def as_float(value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def check_alignment(report: SessionReport, frames: FramesFile, audio: WavFile) -> None:
    audio_start = frames.audio_start_ticks or report.summary.audio_start_ticks
    if audio.samples == 0:
        report.errors.append("no audio samples")
        return
    if audio_start == 0:
        report.errors.append("audio start time missing from frames.bin and session.json")
        return
    offset_s = (audio_start - frames.session_start_ticks) / frames.frequency
    audio_end_s = offset_s + audio.samples / SAMPLE_RATE
    if not -1.0 <= offset_s <= 5.0:
        report.errors.append(f"audio starts {offset_s:+.3f} s from the session start")
    overlap = min(audio_end_s, frames.last_s) - max(offset_s, frames.first_s)
    span = frames.last_s - frames.first_s
    if span > 0 and overlap < 0.9 * span:
        report.errors.append(f"audio covers {max(overlap, 0.0):.1f} s of {span:.1f} s of face frames")
    audio_end_ticks = report.summary.audio_end_ticks
    if report.sync is None and audio_end_ticks > audio_start:
        clock_s = (audio_end_ticks - audio_start) / frames.frequency
        gap_s = clock_s - audio.samples / SAMPLE_RATE
        if abs(gap_s) * 1000.0 > MAX_SYNC_ERROR_MS:
            report.warnings.append(f"audio is {gap_s:+.3f} s off the clock over {clock_s:.0f} s (dropouts or drift)")


def check_sync(report: SessionReport, sync: AudioSync, audio: WavFile | None) -> None:
    if sync.sample_rate != SAMPLE_RATE:
        report.errors.append(f"audio_sync.bin is for {sync.sample_rate} Hz, expected {SAMPLE_RATE}")
        return
    if not sync.monotonic:
        report.errors.append("audio_sync.bin sample counts go backwards")
    if sync.truncated_bytes:
        report.warnings.append(f"audio_sync.bin ends with a partial {sync.truncated_bytes} byte record")
    if audio is not None and report.summary.status == "complete" and sync.total_samples != audio.samples:
        report.errors.append(f"audio_sync.bin ends at {sync.total_samples} samples, audio.wav has {audio.samples}")
    if sync.gap_count:
        report.warnings.append(
            f"filled {sync.gap_count} dropped audio gap(s) with {sync.gap_ms:.0f} ms of silence to stay in sync"
        )
    worst = max(abs(sync.end_offset_ms), sync.max_residual_ms)
    if worst > MAX_SYNC_ERROR_MS:
        report.warnings.append(
            f"audio is up to {worst:.0f} ms off the clock (drift {sync.drift_ppm:+.0f} ppm, "
            + f"end offset {sync.end_offset_ms:+.0f} ms, max residual {sync.max_residual_ms:.0f} ms)"
        )


def check_counts(report: SessionReport, frames: FramesFile, audio: WavFile | None) -> None:
    summary = report.summary
    status = summary.status
    if status != "complete":
        report.warnings.append(f"status is {status!r} (recorder stopped before closing this session)")
    if summary.face_state_bytes not in {0, FACE_STATE_BYTES}:
        report.errors.append("session.json face_state_bytes is not 360")
    if status == "complete" and summary.frame_count != frames.frame_count:
        report.errors.append(f"session.json says {summary.frame_count} frames, frames.bin has {frames.frame_count}")
    if audio is not None and status == "complete" and summary.audio_samples != audio.samples:
        report.errors.append(f"session.json says {summary.audio_samples} samples, audio.wav has {audio.samples}")
    if frames.truncated_bytes:
        report.warnings.append(f"frames.bin ends with a partial {frames.truncated_bytes} byte record")
    if not frames.monotonic:
        report.errors.append("frame timestamps go backwards")
    if frames.valid_face_frames == 0:
        report.errors.append("no valid face frames")
    if frames.max_expression_range < MIN_EXPRESSION_RANGE:
        report.errors.append(f"face barely moves (largest expression range {frames.max_expression_range:.3f})")


def check_audio(report: SessionReport, audio: WavFile) -> None:
    if (audio.sample_rate, audio.channels, audio.sample_width) != (SAMPLE_RATE, 1, 2):
        report.errors.append(
            f"audio.wav is {audio.sample_rate} Hz, {audio.channels} ch, {audio.sample_width * 8}-bit; "
            + "expected 16 kHz mono 16-bit"
        )
    elif audio.probed_blocks and audio.mean_dbfs < SILENT_DBFS:
        report.errors.append(f"mic looks silent ({audio.mean_dbfs:.0f} dBFS)")
    elif audio.probed_blocks and audio.speech_ratio == 0.0:
        report.warnings.append("no speech-level audio found in the sampled seconds")


def inspect_session(directory: Path) -> SessionReport:
    report = SessionReport(name=directory.name, summary=SessionSummary())
    try:
        report.summary = read_summary(directory / "session.json")
    except InspectError as error:
        report.warnings.append(str(error))
    try:
        report.frames = read_frames(directory / "frames.bin")
    except InspectError as error:
        report.errors.append(str(error))
    try:
        report.audio = read_wav(directory / "audio.wav")
    except InspectError as error:
        report.errors.append(str(error))
    sync_path = directory / "audio_sync.bin"
    if sync_path.exists():
        try:
            report.sync = read_audio_sync(sync_path)
        except SyncFileError as error:
            report.errors.append(str(error))
    if report.summary.audio_disconnect_reason:
        report.warnings.append(f"mic disconnected mid-session: {report.summary.audio_disconnect_reason}")
    if report.audio is not None:
        check_audio(report, report.audio)
    if report.sync is not None:
        check_sync(report, report.sync, report.audio)
    if report.frames is not None:
        check_counts(report, report.frames, report.audio)
        if report.audio is not None and report.audio.sample_rate == SAMPLE_RATE:
            check_alignment(report, report.frames, report.audio)
    return report


def format_report(report: SessionReport) -> str:
    lines = [f"{report.name}: {'ok' if report.ok else 'PROBLEM'}"]
    frames = report.frames
    audio = report.audio
    if frames is not None:
        span = frames.last_s - frames.first_s
        rate = frames.frame_count / span if span > 0 else 0.0
        lines.append(
            f"  face   {frames.frame_count} frames over {span:.1f} s ({rate:.1f}/s), "
            + f"{frames.distinct_frames} distinct, face valid {frames.valid_face_frames}, "
            + f"eyes valid {frames.valid_eye_frames}, jaw range {frames.jaw_range:.2f}"
        )
    if audio is not None:
        lines.append(
            f"  audio  {audio.samples / SAMPLE_RATE:.1f} s at {audio.sample_rate} Hz, "
            + f"{audio.mean_dbfs:.0f} dBFS, speech {audio.speech_ratio:.0%} (sampled), "
            + f"mic {report.summary.mic_device}"
        )
    if frames is not None and frames.audio_start_ticks:
        offset = (frames.audio_start_ticks - frames.session_start_ticks) / frames.frequency
        lines.append(f"  sync   audio starts {offset:+.3f} s after the first face frame")
    sync = report.sync
    if sync is not None:
        lines.append(
            f"  clock  {sync.callbacks} callbacks, drift {sync.drift_ppm:+.1f} ppm, "
            + f"max residual {sync.max_residual_ms:.1f} ms, end offset {sync.end_offset_ms:+.1f} ms, "
            + f"{sync.gap_count} gaps filled ({sync.gap_ms:.0f} ms)"
        )
    if frames is not None:
        tail = report.summary.stale_tail_s(frames.frequency)
        if tail is not None:
            lines.append(f"  tail   face unchanged for the last {tail:.1f} s (trim this before training)")
    lines.extend(f"  error  {message}" for message in report.errors)
    lines.extend(f"  warn   {message}" for message in report.warnings)
    return "\n".join(lines)


def session_dirs(root: Path) -> list[Path]:
    if (root / "frames.bin").exists():
        return [root]
    if not root.is_dir():
        return []
    return sorted(path for path in root.iterdir() if path.is_dir() and (path / "frames.bin").exists())


@dataclass
class InspectResult:
    reports: list[SessionReport]
    text: str


def inspect_all(roots: list[Path]) -> InspectResult:
    reports = [inspect_session(directory) for root in roots for directory in session_dirs(root)]
    total_audio = sum(report.audio.samples for report in reports if report.audio) / SAMPLE_RATE
    total_frames = sum(report.frames.frame_count for report in reports if report.frames)
    usable = sum(1 for report in reports if report.ok)
    parts = [format_report(report) for report in reports]
    noun = "session" if len(reports) == 1 else "sessions"
    parts.append(
        f"{len(reports)} {noun}, {usable} usable, {total_audio / 3600:.2f} h audio, {total_frames} face frames"
    )
    return InspectResult(reports, "\n".join(parts))


def report_crash(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
    traceback.print_exception(kind, error, trace)
    _ = sys.stderr.write(f"inspect_session crashed: {error}\n")


def main(argv: list[str] | None = None) -> int:
    sys.excepthook = report_crash
    parser = argparse.ArgumentParser(description="Check recorded Synthetic Face Tracking sessions.")
    _ = parser.add_argument("paths", nargs="*", type=Path, help="session folders or folders of sessions")
    args = parser.parse_args(argv)
    roots: list[Path] = args.paths or [DEFAULT_SESSIONS]
    result = inspect_all(roots)
    if not result.reports:
        _ = sys.stdout.write(f"No sessions found in {', '.join(str(root) for root in roots)}\n")
        return 1
    _ = sys.stdout.write(result.text + "\n")
    return 0 if all(report.ok for report in result.reports) else 1


if __name__ == "__main__":
    raise SystemExit(main())
