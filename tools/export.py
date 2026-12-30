from __future__ import annotations

import argparse
import copy
import io
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from expressions import MOUTH_CHANNELS
from model import ModelShape, SpeechFace
from numpy.typing import NDArray
from output import atomic_output
from torch import Tensor

MAGIC = b"SFTM"
VERSION = 2
ENSEMBLE_VERSION = 3
MAX_ENSEMBLE_MEMBERS = 4
WEIGHT_BYTES = 2
MAX_HEADER_BYTES = 1 << 20
MAX_MODEL_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True)
class ExportInfo:
    name: str
    delay_ms: int
    supported: list[bool]
    scores: list[float]


@dataclass(frozen=True)
class PackedTensor:
    values: Tensor
    half: bool


def packed_tensors(model: SpeechFace) -> list[PackedTensor]:
    encode_weight = model.encode.weight.detach().permute(0, 2, 1).contiguous()
    items: list[PackedTensor] = [
        PackedTensor(model.get_buffer("mean"), half=False),
        PackedTensor(model.get_buffer("scale"), half=False),
        PackedTensor(encode_weight, half=True),
        PackedTensor(model.encode.bias, half=False)
        if model.encode.bias is not None
        else PackedTensor(torch.zeros(model.shape.hidden), half=False),
    ]
    for layer in range(model.shape.layers):
        for part, use_half in (("weight_ih", True), ("weight_hh", True), ("bias_ih", False), ("bias_hh", False)):
            tensor = cast("Tensor", getattr(model.memory, f"{part}_l{layer}"))
            items.append(PackedTensor(tensor, half=use_half))
    items.append(PackedTensor(model.decode.weight, half=True))
    items.append(PackedTensor(model.decode.bias, half=False))
    return items


def quantise_for_reference(model: SpeechFace) -> SpeechFace:
    copy_model = copy.deepcopy(model).cpu()
    _ = copy_model.train(False)
    with torch.no_grad():
        _ = copy_model.encode.weight.copy_(copy_model.encode.weight.half().float())
        for layer in range(copy_model.shape.layers):
            for part in ("weight_ih", "weight_hh"):
                weight = cast("Tensor", getattr(copy_model.memory, f"{part}_l{layer}"))
                _ = weight.copy_(weight.half().float())
        _ = copy_model.decode.weight.copy_(copy_model.decode.weight.half().float())
    return copy_model


def encode_model_bytes(
    model: SpeechFace,
    info: ExportInfo,
    channels: tuple[str, ...] = MOUTH_CHANNELS,
) -> bytes:
    if len(channels) != model.shape.outputs:
        raise ValueError(f"channel list length {len(channels)} does not match model outputs {model.shape.outputs}")
    payload = {
        **asdict(model.shape),
        "weight_bytes": WEIGHT_BYTES,
        **asdict(info),
        "channels": list(channels),
    }
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    buffer = io.BytesIO()
    _ = buffer.write(struct.pack("<4sii", MAGIC, VERSION, len(header)))
    _ = buffer.write(header)
    for item in packed_tensors(model):
        dtype = "<f2" if item.half else "<f4"
        _ = buffer.write(item.values.detach().cpu().numpy().astype(dtype).tobytes())
    return buffer.getvalue()


def write_model(
    path: Path,
    model: SpeechFace,
    info: ExportInfo,
    channels: tuple[str, ...] = MOUTH_CHANNELS,
) -> None:
    data = encode_model_bytes(model, info, channels=channels)
    with atomic_output(path) as stream:
        _ = stream.write(data)


def write_ensemble(
    path: Path,
    models: list[SpeechFace],
    info: ExportInfo,
    channels: tuple[str, ...] = MOUTH_CHANNELS,
) -> None:
    if not 1 <= len(models) <= MAX_ENSEMBLE_MEMBERS:
        raise ValueError(f"ensemble member count must be between 1 and {MAX_ENSEMBLE_MEMBERS}")
    output_counts = {model.shape.outputs for model in models}
    if len(output_counts) != 1 or len(info.supported) != models[0].shape.outputs:
        raise ValueError("ensemble members and export metadata must share the same output count")
    encoded = [encode_model_bytes(model, info, channels=channels) for model in models]
    total_bytes = 12 + sum(4 + len(blob) for blob in encoded)
    if total_bytes > MAX_MODEL_BYTES:
        raise ValueError(f"ensemble size {total_bytes} exceeds limit {MAX_MODEL_BYTES}")
    with atomic_output(path) as stream:
        _ = stream.write(struct.pack("<4sii", MAGIC, ENSEMBLE_VERSION, len(encoded)))
        for blob in encoded:
            _ = stream.write(struct.pack("<i", len(blob)))
            _ = stream.write(blob)


def _read_v2_header_from_stream(stream: io.BufferedReader | io.BytesIO, label: Path, size: int) -> dict[str, object]:
    if size <= 0 or size > MAX_HEADER_BYTES:
        raise ValueError(f"{label} has an invalid header size: {size}")
    raw = stream.read(size)
    if len(raw) != size:
        raise ValueError(f"{label} ended before the full header was read")
    parsed: object = json.loads(raw)
    if not isinstance(parsed, dict):
        raise TypeError(f"{label} header is not a JSON object")
    return cast("dict[str, object]", parsed)


def read_headers(path: Path) -> list[dict[str, object]]:
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) != 12:
            raise ValueError(f"{path} is shorter than the 12-byte model prefix")
        magic, version, third = struct.unpack("<4sii", prefix)
        if magic != MAGIC:
            raise ValueError(f"{path} is not a Synthetic Face Tracking model")
        if version == VERSION:
            return [_read_v2_header_from_stream(stream, path, third)]
        if version != ENSEMBLE_VERSION:
            raise ValueError(f"{path} is not a supported model version: {version}")
        if not 1 <= third <= MAX_ENSEMBLE_MEMBERS:
            raise ValueError(f"{path} has an invalid ensemble member count: {third}")
        headers: list[dict[str, object]] = []
        total_bytes = 12
        for _ in range(third):
            len_raw = stream.read(4)
            if len(len_raw) != 4:
                raise ValueError(f"{path} ended before ensemble member size")
            member_len = int(struct.unpack("<i", len_raw)[0])
            if member_len <= 12 or member_len > MAX_MODEL_BYTES or total_bytes + 4 + member_len > MAX_MODEL_BYTES:
                raise ValueError(f"{path} has an invalid ensemble member size: {member_len}")
            total_bytes += 4 + member_len
            blob = stream.read(member_len)
            if len(blob) != member_len:
                raise ValueError(f"{path} ended before an ensemble member finished")
            member_stream = io.BytesIO(blob)
            m_prefix = member_stream.read(12)
            m_magic, m_version, m_size = struct.unpack("<4sii", m_prefix)
            if m_magic != MAGIC or m_version != VERSION:
                raise ValueError(f"{path} contains an unsupported ensemble member version")
            headers.append(_read_v2_header_from_stream(member_stream, path, m_size))
        return headers


def read_header(path: Path) -> dict[str, object]:
    return read_headers(path)[0]


def write_ensemble_reference(path: Path, models: list[SpeechFace], audio: NDArray[np.int16]) -> None:
    if not 1 <= len(models) <= MAX_ENSEMBLE_MEMBERS:
        raise ValueError(f"ensemble member count must be between 1 and {MAX_ENSEMBLE_MEMBERS}")
    samples = torch.tensor(audio.astype(np.float32) / 32768.0, dtype=torch.float32)[None]
    accum: NDArray[np.float32] | None = None
    with torch.no_grad():
        for model in models:
            quantised = quantise_for_reference(model)
            part: NDArray[np.float32] = quantised(samples)[0].numpy()
            accum = part if accum is None else accum + part
    if accum is None:
        raise ValueError("ensemble must contain at least one model")
    answers = (accum / np.float32(len(models))).astype("<f4")
    with atomic_output(path) as stream:
        _ = stream.write(struct.pack("<ii", len(audio), int(answers.shape[1])))
        _ = stream.write(audio.astype("<i2").tobytes())
        _ = stream.write(answers.tobytes())


def write_reference(path: Path, model: SpeechFace, audio: NDArray[np.int16]) -> None:
    write_ensemble_reference(path, [model], audio)


@dataclass(frozen=True)
class LoadedCheckpoint:
    model: SpeechFace
    supported: list[bool]
    scores: list[float]


def load_checkpoint_model(path: Path) -> LoadedCheckpoint:
    payload = cast("dict[str, object]", torch.load(path, map_location="cpu", weights_only=True))
    shape_dict = cast("dict[str, object]", payload["shape"])
    shape = ModelShape(
        hidden=int(cast("int", shape_dict["hidden"])),
        layers=int(cast("int", shape_dict["layers"])),
        outputs=int(cast("int", shape_dict["outputs"])),
        conv_kernel=int(cast("int", shape_dict.get("conv_kernel", 5))),
        cmn_alpha=float(cast("float", shape_dict.get("cmn_alpha", 0.005))),
        use_delta=bool(shape_dict.get("use_delta", True)),
    )
    model = SpeechFace(shape)
    _ = model.load_state_dict(cast("dict[str, Tensor]", payload["state"]))
    _ = model.train(False)
    raw_supported = cast("list[object]", payload.get("supported", [True] * shape.outputs))
    raw_scores = cast("list[object]", payload.get("scores", [0.0] * shape.outputs))
    supported = [bool(item) for item in raw_supported]
    scores = [float(cast("float", item)) for item in raw_scores]
    return LoadedCheckpoint(model=model, supported=supported, scores=scores)


def main() -> int:
    parser = argparse.ArgumentParser(description="Export one or more checkpoints as an SFTM v2 or v3 model.")
    _ = parser.add_argument("checkpoints", type=Path, nargs="+")
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument("--name", default="base")
    _ = parser.add_argument("--delay-ms", type=int, default=80)
    args = parser.parse_args()
    checkpoints = list(cast("list[Path]", args.checkpoints))
    loaded = [load_checkpoint_model(path) for path in checkpoints]
    models = [item.model for item in loaded]
    supported = loaded[0].supported
    scores = [round(sum(item.scores[idx] for item in loaded) / len(loaded), 3) for idx in range(len(supported))]
    info = ExportInfo(str(args.name), int(args.delay_ms), supported, scores)
    out_path = Path(args.out)
    if len(models) == 1:
        write_model(out_path, models[0], info)
    else:
        write_ensemble(out_path, models, info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
