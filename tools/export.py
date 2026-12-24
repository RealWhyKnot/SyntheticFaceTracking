from __future__ import annotations

import copy
import json
import struct
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from expressions import MOUTH_CHANNELS
from model import SpeechFace
from numpy.typing import NDArray
from output import atomic_output
from torch import Tensor

MAGIC = b"SFTM"
VERSION = 2
WEIGHT_BYTES = 2
MAX_HEADER_BYTES = 1 << 20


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
    _ = copy_model.eval()
    with torch.no_grad():
        _ = copy_model.encode.weight.copy_(copy_model.encode.weight.half().float())
        for layer in range(copy_model.shape.layers):
            for part in ("weight_ih", "weight_hh"):
                weight = cast("Tensor", getattr(copy_model.memory, f"{part}_l{layer}"))
                _ = weight.copy_(weight.half().float())
        _ = copy_model.decode.weight.copy_(copy_model.decode.weight.half().float())
    return copy_model


def write_model(path: Path, model: SpeechFace, info: ExportInfo) -> None:
    payload = {
        **asdict(model.shape),
        "weight_bytes": WEIGHT_BYTES,
        **asdict(info),
        "channels": list(MOUTH_CHANNELS),
    }
    header = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    with atomic_output(path) as stream:
        _ = stream.write(struct.pack("<4sii", MAGIC, VERSION, len(header)))
        _ = stream.write(header)
        for item in packed_tensors(model):
            dtype = "<f2" if item.half else "<f4"
            _ = stream.write(item.values.detach().cpu().numpy().astype(dtype).tobytes())


def read_header(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) != 12:
            raise ValueError(f"{path} is shorter than the 12-byte model prefix")
        magic, version, size = struct.unpack("<4sii", prefix)
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"{path} is not a version {VERSION} model")
        if size <= 0 or size > MAX_HEADER_BYTES:
            raise ValueError(f"{path} has an invalid header size: {size}")
        raw = stream.read(size)
        if len(raw) != size:
            raise ValueError(f"{path} ended before the full header was read")
        parsed: object = json.loads(raw)
        if not isinstance(parsed, dict):
            raise TypeError(f"{path} header is not a JSON object")
        return cast("dict[str, object]", parsed)


def write_reference(path: Path, model: SpeechFace, audio: NDArray[np.int16]) -> None:
    quantised = quantise_for_reference(model)
    samples = torch.tensor(audio.astype(np.float32) / 32768.0, dtype=torch.float32)[None]
    with torch.no_grad():
        answers: NDArray[np.float32] = quantised(samples)[0].numpy()
    with atomic_output(path) as stream:
        _ = stream.write(struct.pack("<ii", len(audio), int(answers.shape[1])))
        _ = stream.write(audio.astype("<i2").tobytes())
        _ = stream.write(answers.astype("<f4").tobytes())
