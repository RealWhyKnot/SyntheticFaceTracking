from __future__ import annotations

import argparse
import json
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import torch
from eye_model import (
    EYE_GRID_HEIGHT,
    EYE_GRID_WIDTH,
    EYE_HEAD_CHANNELS,
    EYE_INPUT_HEIGHT,
    EYE_INPUT_WIDTH,
    ConvBnAct,
    DepthwiseSeparableBlock,
    EyeFaceNet,
)
from numpy.typing import NDArray
from output import atomic_output
from torch import Tensor, nn
from torch_ops import from_numpy

MAGIC = b"SFED"
VERSION = 1
MAX_HEADER_BYTES = 1 << 20
MAX_MODEL_BYTES = 8 << 20


@dataclass(frozen=True)
class EyeExportInfo:
    name: str
    score_threshold: float
    anime_recall: float
    anime_precision: float
    empty_room_fp_rate: float


@dataclass(frozen=True)
class FusedConv:
    weight: Tensor
    bias: Tensor


@dataclass(frozen=True)
class ExportLayers:
    specs: list[dict[str, object]]
    blobs: list[NDArray[np.float16]]


def fuse_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> FusedConv:
    weight = conv.weight.detach().float()
    running_mean = bn.running_mean
    running_var = bn.running_var
    if running_mean is None or running_var is None:
        raise ValueError("BatchNorm must track running stats for export")
    gamma = bn.weight.detach().float()
    beta = bn.bias.detach().float()
    inv_std = torch.rsqrt(running_var.detach().float() + float(bn.eps))
    scale = gamma * inv_std
    fused_weight = weight * scale.reshape(-1, 1, 1, 1)
    conv_bias = conv.bias.detach().float() if conv.bias is not None else torch.zeros_like(beta)
    fused_bias = (conv_bias - running_mean.detach().float()) * scale + beta
    return FusedConv(weight=fused_weight, bias=fused_bias)


def _as_fp16(tensor: Tensor) -> NDArray[np.float16]:
    arr = tensor.detach().cpu().float().numpy()
    if not np.isfinite(arr).all():
        raise ValueError("Non-finite weights detected during eye model export")
    with np.errstate(over="ignore"):
        half = arr.astype("<f2")
    if not np.isfinite(half).all():
        raise ValueError("Weight magnitude overflows float16 during eye model export")
    return half


def _roundtrip_fp16(tensor: Tensor) -> Tensor:
    return from_numpy(_as_fp16(tensor).astype(np.float32))


def _set_identity_bn(bn: nn.BatchNorm2d) -> None:
    with torch.no_grad():
        _ = bn.weight.fill_(1.0)
        _ = bn.bias.zero_()
        if bn.running_mean is not None:
            _ = bn.running_mean.zero_()
        if bn.running_var is not None:
            _ = bn.running_var.fill_(1.0)
    bn.eps = 1e-12


def _replace_with_fused(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    fused_params = fuse_conv_bn(conv, bn)
    fused = nn.Conv2d(
        conv.in_channels,
        conv.out_channels,
        kernel_size=conv.kernel_size[0],
        stride=conv.stride[0],
        padding=int(conv.padding[0]),
        dilation=conv.dilation[0],
        groups=conv.groups,
        bias=True,
    )
    with torch.no_grad():
        _ = fused.weight.copy_(_roundtrip_fp16(fused_params.weight))
        if fused.bias is not None:
            _ = fused.bias.copy_(_roundtrip_fp16(fused_params.bias))
    _set_identity_bn(bn)
    return fused


def quantise_for_reference(model: EyeFaceNet) -> EyeFaceNet:
    clone = EyeFaceNet()
    _ = clone.load_state_dict(model.state_dict())
    _ = clone.train(False)
    for module in clone.modules():
        if isinstance(module, ConvBnAct):
            module.conv = _replace_with_fused(module.conv, module.bn)
        elif isinstance(module, DepthwiseSeparableBlock):
            module.dw = _replace_with_fused(module.dw, module.dw_bn)
            module.pw = _replace_with_fused(module.pw, module.pw_bn)
    clone.fpn_proj = _replace_with_fused(clone.fpn_proj, clone.fpn_bn)
    with torch.no_grad():
        _ = clone.head.weight.copy_(_roundtrip_fp16(clone.head.weight))
        if clone.head.bias is not None:
            _ = clone.head.bias.copy_(_roundtrip_fp16(clone.head.bias))
    return clone


def _collect_layers(model: EyeFaceNet) -> ExportLayers:
    specs: list[dict[str, object]] = []
    blobs: list[NDArray[np.float16]] = []

    def add_conv(block: ConvBnAct) -> None:
        fused = fuse_conv_bn(block.conv, block.bn)
        specs.append(
            {
                "op": "conv",
                "in": int(block.conv.in_channels),
                "out": int(block.conv.out_channels),
                "stride": int(block.stride),
                "dilation": int(block.dilation),
                "act": "hswish",
            }
        )
        blobs.append(_as_fp16(fused.weight.permute(2, 3, 1, 0).contiguous()))
        blobs.append(_as_fp16(fused.bias))

    def add_ds(block: DepthwiseSeparableBlock, save_skip: bool = False) -> None:
        dw_fused = fuse_conv_bn(block.dw, block.dw_bn)
        pw_fused = fuse_conv_bn(block.pw, block.pw_bn)
        specs.append(
            {
                "op": "dsconv",
                "in": int(block.dw.in_channels),
                "out": int(block.pw.out_channels),
                "stride": int(block.stride),
                "dilation": int(block.dilation),
                "residual": bool(block.residual),
                "saveSkip": bool(save_skip),
                "act": "hswish",
            }
        )
        blobs.append(_as_fp16(dw_fused.weight.squeeze(1).permute(1, 2, 0).contiguous()))
        blobs.append(_as_fp16(dw_fused.bias))
        blobs.append(_as_fp16(pw_fused.weight.squeeze(-1).squeeze(-1).permute(1, 0).contiguous()))
        blobs.append(_as_fp16(pw_fused.bias))

    add_conv(model.stem)
    add_ds(model.p2_down)
    add_ds(model.p2_b1)
    add_ds(model.p2_b2, save_skip=True)
    add_ds(model.p3_down)
    add_ds(model.p3_b1)
    add_ds(model.p3_b2)
    add_ds(model.p3_up)
    add_ds(model.p3_ctx)

    fpn_fused = fuse_conv_bn(model.fpn_proj, model.fpn_bn)
    specs.append(
        {
            "op": "fpn_up",
            "in": int(model.fpn_proj.in_channels),
            "out": int(model.fpn_proj.out_channels),
            "act": "hswish",
        }
    )
    blobs.append(_as_fp16(fpn_fused.weight.squeeze(-1).squeeze(-1).permute(1, 0).contiguous()))
    blobs.append(_as_fp16(fpn_fused.bias))

    add_ds(model.out_b1)
    add_ds(model.out_b2)

    head_w = model.head.weight.detach().float()
    head_b = model.head.bias.detach().float() if model.head.bias is not None else torch.zeros(EYE_HEAD_CHANNELS)
    specs.append(
        {
            "op": "head",
            "in": int(model.head.in_channels),
            "out": int(model.head.out_channels),
            "act": "none",
        }
    )
    blobs.append(_as_fp16(head_w.squeeze(-1).squeeze(-1).permute(1, 0).contiguous()))
    blobs.append(_as_fp16(head_b))

    return ExportLayers(specs=specs, blobs=blobs)


def write_eye_model(path: Path, model: EyeFaceNet, info: EyeExportInfo) -> None:
    _ = model.train(False)
    layers = _collect_layers(model)
    header_obj = {
        "name": info.name,
        "inputWidth": EYE_INPUT_WIDTH,
        "inputHeight": EYE_INPUT_HEIGHT,
        "gridWidth": EYE_GRID_WIDTH,
        "gridHeight": EYE_GRID_HEIGHT,
        "scoreThreshold": round(info.score_threshold, 4),
        "animeRecall": round(info.anime_recall, 4),
        "animePrecision": round(info.anime_precision, 4),
        "emptyRoomFpRate": round(info.empty_room_fp_rate, 4),
        "layers": layers.specs,
    }
    header_bytes = json.dumps(header_obj, separators=(",", ":")).encode("utf-8")
    with atomic_output(path) as stream:
        _ = stream.write(struct.pack("<4sii", MAGIC, VERSION, len(header_bytes)))
        _ = stream.write(header_bytes)
        for blob in layers.blobs:
            _ = stream.write(blob.tobytes())


def read_eye_header(path: Path) -> dict[str, object]:
    with path.open("rb") as stream:
        prefix = stream.read(12)
        if len(prefix) != 12:
            raise ValueError(f"{path} is too short to be an SFED model")
        magic, version, header_size = struct.unpack("<4sii", prefix)
        if magic != MAGIC or version != VERSION:
            raise ValueError(f"{path} has unsupported magic/version: {magic!r} v{version}")
        if header_size <= 0 or header_size > MAX_HEADER_BYTES:
            raise ValueError(f"{path} has invalid header size: {header_size}")
        raw = stream.read(header_size)
        if len(raw) != header_size:
            raise ValueError(f"{path} ended before header finished")
        return cast("dict[str, object]", json.loads(raw.decode("utf-8")))


def write_eye_reference(path: Path, model: EyeFaceNet, rgb_frames: NDArray[np.uint8]) -> None:
    if rgb_frames.ndim != 4 or rgb_frames.shape[1:] != (EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, 3):
        raise ValueError("rgb_frames must have shape (N, 72, 128, 3)")
    quantised = quantise_for_reference(model)
    _ = quantised.train(False)
    tensor = from_numpy(rgb_frames.astype(np.float32) / 127.5 - 1.0).permute(0, 3, 1, 2).contiguous()
    with torch.no_grad():
        raw_out = quantised(tensor).permute(0, 2, 3, 1).contiguous().numpy().astype("<f4")
    with atomic_output(path) as stream:
        _ = stream.write(
            struct.pack("<iiii", int(rgb_frames.shape[0]), EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, EYE_HEAD_CHANNELS)
        )
        _ = stream.write(rgb_frames.astype(np.uint8).tobytes())
        _ = stream.write(raw_out.tobytes())


def main() -> int:
    parser = argparse.ArgumentParser(description="Export a trained EyeFaceNet checkpoint to SFED v1.")
    _ = parser.add_argument("checkpoint", type=Path)
    _ = parser.add_argument("--out", type=Path, required=True)
    _ = parser.add_argument("--name", default="eye_face")
    args = parser.parse_args()
    payload = cast("dict[str, object]", torch.load(Path(args.checkpoint), map_location="cpu", weights_only=True))
    model = EyeFaceNet()
    _ = model.load_state_dict(cast("dict[str, Tensor]", payload["state"]))
    info = EyeExportInfo(
        name=str(args.name),
        score_threshold=float(cast("float", payload.get("score_threshold", 0.45))),
        anime_recall=float(cast("float", payload.get("anime_recall", 0.0))),
        anime_precision=float(cast("float", payload.get("anime_precision", 0.0))),
        empty_room_fp_rate=float(cast("float", payload.get("empty_room_fp_rate", 0.0))),
    )
    write_eye_model(Path(args.out), model, info)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
