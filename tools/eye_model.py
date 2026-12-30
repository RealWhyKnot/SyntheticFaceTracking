from __future__ import annotations

from dataclasses import dataclass
from typing import override

import torch
from torch import Tensor, nn
from torch.nn import functional as nn_func

EYE_INPUT_WIDTH = 128
EYE_INPUT_HEIGHT = 72
EYE_GRID_WIDTH = 32
EYE_GRID_HEIGHT = 18
EYE_STRIDE = 4
EYE_HEAD_CHANNELS = 5


@dataclass(frozen=True)
class EyeDetection:
    norm_x: float
    norm_y: float
    width: float
    height: float
    confidence: float


class ConvBnAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1) -> None:
        super().__init__()
        self.stride = stride
        self.dilation = dilation
        self.conv = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=dilation, dilation=dilation, bias=False
        )
        self.bn = nn.BatchNorm2d(out_ch)
        self.act = nn.Hardswish()

    @override
    def forward(self, inputs: Tensor) -> Tensor:
        return self.act(self.bn(self.conv(inputs)))


class DepthwiseSeparableBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, dilation: int = 1, residual: bool = False) -> None:
        super().__init__()
        self.stride = stride
        self.dilation = dilation
        self.residual = residual and stride == 1 and in_ch == out_ch
        self.dw = nn.Conv2d(
            in_ch,
            in_ch,
            kernel_size=3,
            stride=stride,
            padding=dilation,
            dilation=dilation,
            groups=in_ch,
            bias=False,
        )
        self.dw_bn = nn.BatchNorm2d(in_ch)
        self.dw_act = nn.Hardswish()
        self.pw = nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=1, padding=0, bias=False)
        self.pw_bn = nn.BatchNorm2d(out_ch)
        self.pw_act = nn.Hardswish()

    @override
    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.dw_act(self.dw_bn(self.dw(inputs)))
        hidden = self.pw_bn(self.pw(hidden))
        if self.residual:
            hidden = hidden + inputs
        return self.pw_act(hidden)


class EyeFaceNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.stem = ConvBnAct(3, 16, stride=2, dilation=1)
        self.p2_down = DepthwiseSeparableBlock(16, 32, stride=2, dilation=1, residual=False)
        self.p2_b1 = DepthwiseSeparableBlock(32, 32, stride=1, dilation=1, residual=True)
        self.p2_b2 = DepthwiseSeparableBlock(32, 32, stride=1, dilation=1, residual=True)

        self.p3_down = DepthwiseSeparableBlock(32, 64, stride=2, dilation=1, residual=False)
        self.p3_b1 = DepthwiseSeparableBlock(64, 64, stride=1, dilation=1, residual=True)
        self.p3_b2 = DepthwiseSeparableBlock(64, 64, stride=1, dilation=2, residual=True)
        self.p3_up = DepthwiseSeparableBlock(64, 96, stride=1, dilation=1, residual=False)
        self.p3_ctx = DepthwiseSeparableBlock(96, 96, stride=1, dilation=2, residual=True)

        self.fpn_proj = nn.Conv2d(96, 32, kernel_size=1, stride=1, padding=0, bias=False)
        self.fpn_bn = nn.BatchNorm2d(32)
        self.fpn_act = nn.Hardswish()

        self.out_b1 = DepthwiseSeparableBlock(32, 32, stride=1, dilation=1, residual=True)
        self.out_b2 = DepthwiseSeparableBlock(32, 32, stride=1, dilation=1, residual=True)
        self.head = nn.Conv2d(32, EYE_HEAD_CHANNELS, kernel_size=1, stride=1, padding=0, bias=True)
        if self.head.bias is not None:
            with torch.no_grad():
                _ = self.head.bias[0].fill_(-3.0)

    @override
    def forward(self, inputs: Tensor) -> Tensor:
        hidden = self.stem(inputs)
        p2 = self.p2_b2(self.p2_b1(self.p2_down(hidden)))
        p3 = self.p3_ctx(self.p3_up(self.p3_b2(self.p3_b1(self.p3_down(p2)))))
        proj = self.fpn_bn(self.fpn_proj(p3))
        up = nn_func.interpolate(proj, scale_factor=2.0, mode="nearest")
        fused = self.fpn_act(up + p2)
        feat = self.out_b2(self.out_b1(fused))
        return self.head(feat)


def decode_detections(
    raw_output: Tensor,
    score_threshold: float = 0.45,
    max_detections: int = 4,
) -> list[list[EyeDetection]]:
    probs = torch.sigmoid(raw_output[:, 0:1])
    pooled = nn_func.max_pool2d(probs, kernel_size=3, stride=1, padding=1)
    is_peak = (probs == pooled) & (probs >= score_threshold)

    dx = torch.sigmoid(raw_output[:, 1])
    dy = torch.sigmoid(raw_output[:, 2])
    bw = torch.exp(raw_output[:, 3].clamp(-4.0, 1.0))
    bh = torch.exp(raw_output[:, 4].clamp(-4.0, 1.0))

    results: list[list[EyeDetection]] = []
    batch_size = int(raw_output.shape[0])
    for batch_idx in range(batch_size):
        ys, xs = torch.where(is_peak[batch_idx, 0])
        if ys.numel() == 0:
            results.append([])
            continue
        scores = probs[batch_idx, 0, ys, xs]
        order = torch.argsort(scores, descending=True)
        picked: list[EyeDetection] = []
        for rank in range(int(order.numel())):
            idx = int(order[rank].item())
            gy = int(ys[idx].item())
            gx = int(xs[idx].item())
            conf = float(scores[idx].item())
            cx_px = (gx + float(dx[batch_idx, gy, gx].item())) * EYE_STRIDE
            cy_px = (gy + float(dy[batch_idx, gy, gx].item())) * EYE_STRIDE
            w_norm = float(bw[batch_idx, gy, gx].item())
            h_norm = float(bh[batch_idx, gy, gx].item())
            norm_x = (cx_px / EYE_INPUT_WIDTH) * 2.0 - 1.0
            norm_y = 1.0 - (cy_px / EYE_INPUT_HEIGHT) * 2.0
            overlap = False
            for existing in picked:
                min_dx = max(0.06, (existing.width + w_norm) * 0.55)
                min_dy = max(0.08, (existing.height + h_norm) * 0.55)
                if abs(existing.norm_x - norm_x) < min_dx and abs(existing.norm_y - norm_y) < min_dy:
                    overlap = True
                    break
            if not overlap:
                picked.append(EyeDetection(norm_x, norm_y, w_norm, h_norm, conf))
                if len(picked) >= max_detections:
                    break
        results.append(picked)
    return results
