from __future__ import annotations

import argparse
import hashlib
import http.client
import io
import json
import logging
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from math import gcd
from pathlib import Path
from typing import IO, TypedDict, cast, override

import numpy as np
from clips import FACE_RATE, SAMPLE_RATE, SAMPLES_PER_FRAME, Clip, save_clip
from expressions import ARKIT_TO_VD, EXPRESSIONS, INDEX
from numpy.typing import NDArray
from output import atomic_output
from scipy.io import wavfile
from scipy.signal import resample_poly

LOG = logging.getLogger(__name__)
DATASET = "haiyangliu0/BEAT"
REVISION = "604f5eca9d8dc2e1b8c3ed21045f9e24a7b6d3ff"
EXPECTED_CLIPS = 1945
HUB = "https://huggingface.co"
FOLDER = "beat_english_v0.2.1/"
ATTEMPTS = 5
TIMEOUT_S = 120
MAX_RESPONSE_BYTES = 128 * 1024 * 1024
READ_CHUNK_BYTES = 1024 * 1024


class HttpsOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    @override
    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: IO[bytes],
        code: int,
        msg: str,
        headers: http.client.HTTPMessage,
        newurl: str,
    ) -> urllib.request.Request | None:
        if not newurl.startswith("https://"):
            raise urllib.error.URLError(f"refusing non-HTTPS redirect: {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


OPENER = urllib.request.build_opener(urllib.request.HTTPSHandler(), HttpsOnlyRedirectHandler())


def fetch(url: str) -> bytes:
    if not url.startswith("https://"):
        raise ValueError(f"refusing non-HTTPS URL: {url}")
    for attempt in range(ATTEMPTS):
        try:
            with OPENER.open(url, timeout=TIMEOUT_S) as response:
                chunks: list[bytes] = []
                total = 0
                while True:
                    chunk = bytes(response.read(READ_CHUNK_BYTES))
                    if not chunk:
                        break
                    total += len(chunk)
                    if total > MAX_RESPONSE_BYTES:
                        raise ValueError(f"response from {url} exceeded {MAX_RESPONSE_BYTES} bytes")
                    chunks.append(chunk)
                return b"".join(chunks)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            missing = isinstance(error, urllib.error.HTTPError) and error.code == 404
            if missing or attempt == ATTEMPTS - 1:
                raise
            time.sleep(2.0**attempt)
    raise AssertionError("unreachable")


class HubFile(TypedDict):
    rfilename: str
    lfs: dict[str, str]


@dataclass(frozen=True)
class SourceClip:
    name: str
    audio_hash: str
    capture_hash: str
    textgrid_hash: str | None = None

    def destination(self, output: Path) -> Path:
        leaf = Path(self.name).name
        if not leaf or leaf in {".", ".."}:
            raise ValueError(f"unsafe clip filename: {self.name}")
        target = (output / f"{leaf}.npz").resolve()
        if not target.is_relative_to(output.resolve()):
            raise ValueError(f"clip path escapes output directory: {self.name}")
        return target

    def textgrid_destination(self, output: Path) -> Path:
        leaf = Path(self.name).name
        if not leaf or leaf in {".", ".."}:
            raise ValueError(f"unsafe clip filename: {self.name}")
        folder = (output / "textgrids").resolve()
        target = (folder / f"{leaf}.TextGrid").resolve()
        if not target.is_relative_to(folder):
            raise ValueError(f"textgrid path escapes output directory: {self.name}")
        return target


def _is_safe_remote_path(path: str) -> bool:
    if not path.startswith(FOLDER) or "\\" in path or any(ord(char) < 32 for char in path):
        return False
    parts = path.split("/")
    return all(part and part not in {".", ".."} for part in parts)


def list_clips() -> list[SourceClip]:
    url = f"{HUB}/api/datasets/{DATASET}/revision/{REVISION}?blobs=true"
    listing = cast("dict[str, object]", json.loads(fetch(url)))
    if listing.get("sha") != REVISION:
        raise ValueError("unexpected BEAT revision")
    files = cast("list[HubFile]", listing["siblings"])
    hashes = {
        item["rfilename"]: item["lfs"]["sha256"]
        for item in files
        if _is_safe_remote_path(item["rfilename"]) and item["rfilename"].endswith((".json", ".wav", ".TextGrid"))
    }
    clips = [
        SourceClip(
            name,
            hashes[name + ".wav"],
            hashes[name + ".json"],
            hashes.get(name + ".TextGrid"),
        )
        for name in sorted(key.removesuffix(".json") for key in hashes if key.endswith(".json"))
        if name + ".wav" in hashes
    ]
    if len(clips) != EXPECTED_CLIPS or len({Path(clip.name).name.casefold() for clip in clips}) != len(clips):
        raise ValueError(f"expected {EXPECTED_CLIPS} distinct BEAT speech and face pairs, found {len(clips)}")
    return clips


def read_audio(data: bytes) -> NDArray[np.int16]:
    rate, samples = wavfile.read(io.BytesIO(data))
    if rate <= 0:
        raise ValueError(f"invalid audio sample rate: {rate}")
    mono: NDArray[np.float32] = samples.astype(np.float32)
    if np.issubdtype(samples.dtype, np.integer):
        int_dtype = cast("np.dtype[np.integer]", samples.dtype)
        mono *= 32768.0 / (float(np.iinfo(int_dtype).max) + 1.0)
    else:
        mono *= 32767.0
    if mono.ndim == 2:
        mono = mono.mean(axis=1).astype(np.float32)
    if rate != SAMPLE_RATE:
        divisor = gcd(rate, SAMPLE_RATE)
        mono = resample_poly(mono, SAMPLE_RATE // divisor, rate // divisor).astype(np.float32)
    return np.clip(np.rint(mono), -32768, 32767).astype(np.int16)


def convert(speaker: str, wav: bytes, capture: bytes) -> Clip:
    audio = read_audio(wav)
    document = cast("dict[str, object]", json.loads(capture))
    names = cast("list[str]", document["names"])
    raw_frames = cast("list[dict[str, object]]", document["frames"])
    if not raw_frames:
        raise ValueError("capture contains no frames")
    times = np.array([cast("float", frame["time"]) for frame in raw_frames], dtype=np.float64)
    weights = np.array([cast("list[float]", frame["weights"]) for frame in raw_frames], dtype=np.float32)
    if weights.ndim != 2 or weights.shape[1] != len(names):
        raise ValueError("capture weights shape does not match channel names")
    if not bool(np.isfinite(times).all()) or not bool(np.isfinite(weights).all()):
        raise ValueError("capture contains non-finite values")
    order = np.argsort(times, kind="stable")
    times, weights = times[order], weights[order]

    frames = len(audio) // SAMPLES_PER_FRAME
    grid = (np.arange(frames) + 1) / FACE_RATE
    face = np.zeros((frames, len(EXPRESSIONS)), dtype=np.float32)
    channels = np.zeros(len(EXPRESSIONS), dtype=np.bool_)
    for column, name in enumerate(names):
        for target in ARKIT_TO_VD.get(name, ()):
            face[:, INDEX[target]] = np.interp(grid, times, weights[:, column])
            channels[INDEX[target]] = True
    valid = (grid >= times[0]) & (grid <= times[-1])
    return Clip(speaker, audio[: frames * SAMPLES_PER_FRAME], face, valid, channels)


def fetch_checked(filename: str, expected: str) -> bytes:
    if not _is_safe_remote_path(filename):
        raise ValueError(f"unsafe remote path: {filename}")
    encoded = urllib.parse.quote(filename, safe="/")
    data = fetch(f"{HUB}/datasets/{DATASET}/resolve/{REVISION}/{encoded}")
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"SHA-256 mismatch for {filename}")
    return data


def fetch_clip(clip: SourceClip, output: Path, with_textgrids: bool = False) -> None:
    if not cached(clip.destination(output)):
        speaker = "beat-" + clip.name.rsplit("/", 2)[-2]
        audio = fetch_checked(f"{clip.name}.wav", clip.audio_hash)
        capture = fetch_checked(f"{clip.name}.json", clip.capture_hash)
        save_clip(clip.destination(output), convert(speaker, audio, capture))
    if with_textgrids and clip.textgrid_hash is not None:
        tg_path = clip.textgrid_destination(output)
        if not (tg_path.is_file() and tg_path.stat().st_size > 0):
            tg_bytes = fetch_checked(f"{clip.name}.TextGrid", clip.textgrid_hash)
            with atomic_output(tg_path) as stream:
                _ = stream.write(tg_bytes)


def cached(path: Path) -> bool:
    try:
        with zipfile.ZipFile(path) as saved:
            return {"speaker.npy", "audio.npy", "face.npy", "valid.npy", "channels.npy"}.issubset(saved.namelist())
    except (FileNotFoundError, zipfile.BadZipFile):
        return False


def _needs_fetch(clip: SourceClip, output: Path, with_textgrids: bool) -> bool:
    if not cached(clip.destination(output)):
        return True
    if with_textgrids and clip.textgrid_hash is not None:
        tg_path = clip.textgrid_destination(output)
        return not (tg_path.is_file() and tg_path.stat().st_size > 0)
    return False


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Download BEAT speech and face capture and convert it to training clips."
    )
    _ = parser.add_argument("--output", type=Path, default=Path(__file__).parent.parent / "data" / "beat")
    _ = parser.add_argument("--workers", type=int, default=16)
    _ = parser.add_argument("--limit", type=int, default=0, help="stop after this many clips (0 = all)")
    _ = parser.add_argument("--textgrids", action="store_true", help="also download SHA-256-verified TextGrid phones")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    if args.workers < 1 or args.limit < 0:
        parser.error("--workers must be positive and --limit cannot be negative")
    clips = list_clips()
    if args.limit:
        clips = clips[:: max(1, len(clips) // args.limit)][: args.limit]
    with_textgrids = bool(args.textgrids)
    todo = [clip for clip in clips if _needs_fetch(clip, args.output, with_textgrids)]
    LOG.info("%d clips, %d to download", len(clips), len(todo))
    failures = 0
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(fetch_clip, clip, args.output, with_textgrids): clip.name for clip in todo}
        for done, job in enumerate(as_completed(jobs), start=1):
            error = job.exception()
            if error is not None:
                failures += 1
                LOG.error("failed %s: %s", jobs[job], error)
            if done % 50 == 0:
                LOG.info("%d/%d", done, len(todo))
    LOG.info("done, %d failed", failures)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
