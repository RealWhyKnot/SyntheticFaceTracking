from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from eye_model import (
    EYE_GRID_HEIGHT,
    EYE_GRID_WIDTH,
    EYE_INPUT_HEIGHT,
    EYE_INPUT_WIDTH,
    EYE_STRIDE,
)
from numpy.typing import NDArray
from torch.nn import functional as nn_func
from torch_ops import from_numpy

ANIME_FACE_EYE_FRAC = 0.44
ANIME_HEAD_EYE_FRAC = 0.56
HUMAN_FACE_EYE_FRAC = 0.42
MIN_RENDERED_BOX_PX = 6.0


@dataclass(frozen=True)
class BoxSample:
    image: NDArray[np.uint8]
    boxes: NDArray[np.float32]


@dataclass(frozen=True)
class RenderedScene:
    canvas: NDArray[np.float32]
    targets: list[tuple[float, float, float, float]]


@dataclass(frozen=True)
class TargetMaps:
    heatmap: NDArray[np.float32]
    reg: NDArray[np.float32]
    mask: NDArray[np.float32]


@dataclass(frozen=True)
class EyeTrainBatch:
    images: NDArray[np.float32]
    heatmaps: NDArray[np.float32]
    regs: NDArray[np.float32]
    masks: NDArray[np.float32]


@dataclass(frozen=True)
class BoxEvalSet:
    frames: list[NDArray[np.uint8]]
    gt_boxes: list[list[tuple[float, float, float, float, float, float]]]


@dataclass(frozen=True)
class EvalSuite:
    anime_face: BoxEvalSet
    anime_head: BoxEvalSet
    human: BoxEvalSet
    neg_frames: list[NDArray[np.uint8]]


@dataclass
class BoxDataset:
    img_buf: NDArray[np.uint8]
    img_offs: NDArray[np.int64]
    shapes: NDArray[np.int32]
    box_buf: NDArray[np.float32]
    box_offs: NDArray[np.int64]
    eye_frac: float

    @property
    def count(self) -> int:
        return int(self.shapes.shape[0])

    def get(self, index: int) -> BoxSample:
        height = int(self.shapes[index, 0])
        width = int(self.shapes[index, 1])
        img = self.img_buf[int(self.img_offs[index]) : int(self.img_offs[index + 1])].reshape(height, width, 3)
        boxes = self.box_buf[int(self.box_offs[index]) : int(self.box_offs[index + 1])]
        return BoxSample(image=img, boxes=boxes)


def load_box_dataset(path: Path, eye_frac: float) -> BoxDataset:
    data = np.load(path)
    return BoxDataset(
        img_buf=cast("NDArray[np.uint8]", data["img_buf"]),
        img_offs=cast("NDArray[np.int64]", data["img_offs"]),
        shapes=cast("NDArray[np.int32]", data["shapes"]),
        box_buf=cast("NDArray[np.float32]", data["box_buf"]),
        box_offs=cast("NDArray[np.int64]", data["box_offs"]),
        eye_frac=eye_frac,
    )


def resize_rgb_np(img: NDArray[np.uint8], out_h: int, out_w: int) -> NDArray[np.float32]:
    tensor = from_numpy(img).permute(2, 0, 1).unsqueeze(0).float()
    resized = nn_func.interpolate(tensor, size=(out_h, out_w), mode="bilinear", align_corners=False)
    return cast("NDArray[np.float32]", resized[0].permute(1, 2, 0).numpy())


def _elliptical_mask(height: int, width: int) -> NDArray[np.float32]:
    yy = np.linspace(-1.0, 1.0, height, dtype=np.float32)[:, None]
    xx = np.linspace(-1.0, 1.0, width, dtype=np.float32)[None, :]
    radius = np.sqrt(xx * xx + yy * yy)
    return np.clip((1.02 - radius) * 5.0, 0.0, 1.0).astype(np.float32)[:, :, None]


def render_scene_crop(
    img: NDArray[np.uint8],
    boxes: NDArray[np.float32],
    eye_frac: float,
    rng: np.random.Generator,
    augment: bool,
) -> RenderedScene:
    ih, iw = img.shape[0], img.shape[1]
    target_aspect = EYE_INPUT_WIDTH / EYE_INPUT_HEIGHT

    if augment and len(boxes) > 0 and rng.random() < 0.75:
        focus = boxes[int(rng.integers(0, len(boxes)))]
        fcx = float((focus[0] + focus[2]) * 0.5)
        fcy = float(focus[1] + (focus[3] - focus[1]) * eye_frac)
        crop_scale = float(rng.uniform(0.38, 1.0))
        if iw / ih >= target_aspect:
            ch = max(16.0, ih * crop_scale)
            cw = ch * target_aspect
            if cw > iw:
                cw = float(iw)
                ch = cw / target_aspect
        else:
            cw = max(16.0, iw * crop_scale)
            ch = cw / target_aspect
            if ch > ih:
                ch = float(ih)
                cw = ch * target_aspect
        cx_px = fcx * iw + float(rng.uniform(-0.35, 0.35)) * cw
        cy_px = fcy * ih + float(rng.uniform(-0.35, 0.35)) * ch
        x0 = round(float(np.clip(cx_px - cw * 0.5, 0.0, max(0.0, iw - cw))))
        y0 = round(float(np.clip(cy_px - ch * 0.5, 0.0, max(0.0, ih - ch))))
        x1 = min(iw, max(x0 + 8, round(x0 + cw)))
        y1 = min(ih, max(y0 + 8, round(y0 + ch)))
        crop = img[y0:y1, x0:x1]
        canvas = resize_rgb_np(crop, EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH)
        cw_actual = float(x1 - x0)
        ch_actual = float(y1 - y0)
        targets: list[tuple[float, float, float, float]] = []
        for box in boxes:
            bx1 = (float(box[0]) * iw - x0) / cw_actual * EYE_INPUT_WIDTH
            by1 = (float(box[1]) * ih - y0) / ch_actual * EYE_INPUT_HEIGHT
            bx2 = (float(box[2]) * iw - x0) / cw_actual * EYE_INPUT_WIDTH
            by2 = (float(box[3]) * ih - y0) / ch_actual * EYE_INPUT_HEIGHT
            bw = bx2 - bx1
            bh = by2 - by1
            ecx = (bx1 + bx2) * 0.5
            ecy = by1 + bh * eye_frac
            if (
                bw >= MIN_RENDERED_BOX_PX
                and bh >= MIN_RENDERED_BOX_PX
                and 1.5 <= ecx <= EYE_INPUT_WIDTH - 1.5
                and 1.5 <= ecy <= EYE_INPUT_HEIGHT - 1.5
            ):
                targets.append((ecx, ecy, bw, bh))
        return RenderedScene(canvas=canvas, targets=targets)

    scale = min(EYE_INPUT_WIDTH / iw, EYE_INPUT_HEIGHT / ih)
    nw = max(8, round(iw * scale))
    nh = max(8, round(ih * scale))
    resized = resize_rgb_np(img, nh, nw)
    ox = (EYE_INPUT_WIDTH - nw) // 2
    oy = (EYE_INPUT_HEIGHT - nh) // 2
    canvas = np.zeros((EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, 3), dtype=np.float32)
    if augment:
        bg_val = rng.uniform(0.0, 90.0, size=(1, 1, 3)).astype(np.float32)
        canvas[:] = bg_val
    canvas[oy : oy + nh, ox : ox + nw] = resized
    targets = []
    for box in boxes:
        bx1 = ox + float(box[0]) * nw
        by1 = oy + float(box[1]) * nh
        bx2 = ox + float(box[2]) * nw
        by2 = oy + float(box[3]) * nh
        bw = bx2 - bx1
        bh = by2 - by1
        ecx = (bx1 + bx2) * 0.5
        ecy = by1 + bh * eye_frac
        if (
            bw >= MIN_RENDERED_BOX_PX
            and bh >= MIN_RENDERED_BOX_PX
            and 1.5 <= ecx <= EYE_INPUT_WIDTH - 1.5
            and 1.5 <= ecy <= EYE_INPUT_HEIGHT - 1.5
        ):
            targets.append((ecx, ecy, bw, bh))
    return RenderedScene(canvas=canvas, targets=targets)


def render_distant_scene_in_room(
    img: NDArray[np.uint8],
    boxes: NDArray[np.float32],
    eye_frac: float,
    bg_room: NDArray[np.uint8],
    rng: np.random.Generator,
    extra_img: NDArray[np.uint8] | None = None,
    extra_boxes: NDArray[np.float32] | None = None,
) -> RenderedScene:
    canvas = resize_rgb_np(bg_room, EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH)
    pairs: list[tuple[NDArray[np.uint8], NDArray[np.float32]]] = [(img, boxes)]
    if extra_img is not None and extra_boxes is not None and len(extra_boxes) > 0:
        pairs.append((extra_img, extra_boxes))
    targets: list[tuple[float, float, float, float]] = []
    placed: list[tuple[float, float, float, float]] = []
    for src_img, src_boxes in pairs:
        if len(src_boxes) == 0:
            continue
        ih, iw = src_img.shape[0], src_img.shape[1]
        focus = src_boxes[int(rng.integers(0, len(src_boxes)))]
        fx1 = max(0, round((float(focus[0]) - 0.15 * float(focus[2] - focus[0])) * iw))
        fy1 = max(0, round((float(focus[1]) - 0.15 * float(focus[3] - focus[1])) * ih))
        fx2 = min(iw, round((float(focus[2]) + 0.15 * float(focus[2] - focus[0])) * iw))
        fy2 = min(ih, round((float(focus[3]) + 0.15 * float(focus[3] - focus[1])) * ih))
        if fx2 - fx1 < 6 or fy2 - fy1 < 6:
            continue
        patch = src_img[fy1:fy2, fx1:fx2]
        target_h = round(float(np.exp(rng.uniform(math.log(9.0), math.log(36.0)))))
        aspect = (fx2 - fx1) / max(1.0, float(fy2 - fy1))
        target_w = max(8, min(EYE_INPUT_WIDTH - 4, round(target_h * aspect)))
        target_h = max(8, min(EYE_INPUT_HEIGHT - 4, target_h))
        for _attempt in range(8):
            px = int(rng.integers(2, max(3, EYE_INPUT_WIDTH - target_w - 2)))
            py = int(rng.integers(2, max(3, EYE_INPUT_HEIGHT - target_h - 2)))
            bx1 = px + ((float(focus[0]) * iw - fx1) / (fx2 - fx1)) * target_w
            by1 = py + ((float(focus[1]) * ih - fy1) / (fy2 - fy1)) * target_h
            bx2 = px + ((float(focus[2]) * iw - fx1) / (fx2 - fx1)) * target_w
            by2 = py + ((float(focus[3]) * ih - fy1) / (fy2 - fy1)) * target_h
            bw = max(MIN_RENDERED_BOX_PX, bx2 - bx1)
            bh = max(MIN_RENDERED_BOX_PX, by2 - by1)
            ecx = (bx1 + bx2) * 0.5
            ecy = by1 + bh * eye_frac
            if all(
                abs(ecx - ocx) > (bw + ow) * 0.60 or abs(ecy - ocy) > (bh + oh) * 0.60 for ocx, ocy, ow, oh in placed
            ):
                resized = resize_rgb_np(patch, target_h, target_w)
                bg_patch = canvas[py : py + target_h, px : px + target_w]
                bg_mean = float(bg_patch.mean())
                p_mean = max(10.0, float(resized.mean()))
                gain = float(np.clip(0.55 + 0.45 * (bg_mean / p_mean), 0.45, 1.55))
                resized = np.clip(resized * gain, 0.0, 255.0).astype(np.float32)
                mask = _elliptical_mask(target_h, target_w)
                canvas[py : py + target_h, px : px + target_w] = resized * mask + bg_patch * (1.0 - mask)
                targets.append((ecx, ecy, bw, bh))
                placed.append((ecx, ecy, bw, bh))
                break
    return RenderedScene(canvas=canvas, targets=targets)


def render_human_composite(
    human_faces: NDArray[np.uint8],
    bg_room: NDArray[np.uint8],
    rng: np.random.Generator,
    n_faces: int,
) -> RenderedScene:
    canvas = resize_rgb_np(bg_room, EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH)
    targets: list[tuple[float, float, float, float]] = []
    if len(human_faces) == 0 or n_faces <= 0:
        return RenderedScene(canvas=canvas, targets=targets)
    placed: list[tuple[float, float, float, float]] = []
    for _ in range(n_faces):
        face = human_faces[int(rng.integers(0, len(human_faces)))]
        side = round(float(np.exp(rng.uniform(math.log(9.0), math.log(44.0)))))
        face_w = max(8, min(EYE_INPUT_WIDTH - 4, round(side * float(rng.uniform(0.85, 1.15)))))
        face_h = max(8, min(EYE_INPUT_HEIGHT - 4, side))
        for _attempt in range(8):
            px = int(rng.integers(2, max(3, EYE_INPUT_WIDTH - face_w - 2)))
            py = int(rng.integers(2, max(3, EYE_INPUT_HEIGHT - face_h - 2)))
            cx = px + face_w * 0.5
            cy = py + face_h * HUMAN_FACE_EYE_FRAC
            if all(
                abs(cx - ocx) > (face_w + ow) * 0.55 or abs(cy - ocy) > (face_h + oh) * 0.55
                for ocx, ocy, ow, oh in placed
            ):
                resized = resize_rgb_np(face, face_h, face_w)
                bg_patch = canvas[py : py + face_h, px : px + face_w]
                bg_mean = float(bg_patch.mean())
                f_mean = max(12.0, float(resized.mean()))
                gain = float(np.clip(0.55 + 0.45 * (bg_mean / f_mean), 0.45, 1.55))
                resized = np.clip(resized * gain, 0.0, 255.0).astype(np.float32)
                mask = _elliptical_mask(face_h, face_w)
                canvas[py : py + face_h, px : px + face_w] = resized * mask + bg_patch * (1.0 - mask)
                targets.append((cx, cy, float(face_w), float(face_h)))
                placed.append((cx, cy, float(face_w), float(face_h)))
                break
    return RenderedScene(canvas=canvas, targets=targets)


def render_hard_negative(bg_room: NDArray[np.uint8], rng: np.random.Generator) -> NDArray[np.float32]:
    canvas = resize_rgb_np(bg_room, EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH)
    mode = float(rng.random())
    if mode < 0.45:
        return canvas
    if mode < 0.65:
        count = int(rng.integers(2, 6))
        for _ in range(count):
            pos_x = int(rng.integers(4, EYE_INPUT_WIDTH - 12))
            pos_y = int(rng.integers(4, EYE_INPUT_HEIGHT - 12))
            box_w = int(rng.integers(4, 24))
            box_h = int(rng.integers(3, 18))
            col = rng.uniform(140.0, 255.0, size=(1, 1, 3)).astype(np.float32)
            canvas[pos_y : min(EYE_INPUT_HEIGHT, pos_y + box_h), pos_x : min(EYE_INPUT_WIDTH, pos_x + box_w)] = col
        return canvas
    if mode < 0.82:
        period = int(rng.integers(4, 14))
        ys = np.arange(EYE_INPUT_HEIGHT)[:, None]
        xs = np.arange(EYE_INPUT_WIDTH)[None, :]
        if rng.random() < 0.5:
            pat = (((xs // period) + (ys // period)) % 2).astype(np.float32)[:, :, None]
        else:
            pat = ((ys // period) % 2).astype(np.float32)[:, :, None]
        lo = rng.uniform(10.0, 90.0, size=(1, 1, 3)).astype(np.float32)
        hi = rng.uniform(130.0, 245.0, size=(1, 1, 3)).astype(np.float32)
        alpha = float(rng.uniform(0.35, 0.95))
        return (canvas * (1.0 - alpha) + (lo + pat * (hi - lo)) * alpha).astype(np.float32)
    pos_x = int(rng.integers(8, EYE_INPUT_WIDTH - 48))
    pos_y = int(rng.integers(8, EYE_INPUT_HEIGHT - 32))
    box_w = int(rng.integers(24, 52))
    box_h = int(rng.integers(16, 36))
    panel = rng.uniform(15.0, 55.0, size=(1, 1, 3)).astype(np.float32)
    canvas[pos_y : min(EYE_INPUT_HEIGHT, pos_y + box_h), pos_x : min(EYE_INPUT_WIDTH, pos_x + box_w)] = panel
    for row in range(pos_y + 3, min(EYE_INPUT_HEIGHT - 2, pos_y + box_h - 2), 5):
        bar_w = int(rng.integers(8, max(9, box_w - 6)))
        col = rng.uniform(140.0, 250.0, size=(1, 1, 3)).astype(np.float32)
        canvas[row : row + 2, pos_x + 3 : min(EYE_INPUT_WIDTH, pos_x + 3 + bar_w)] = col
    return canvas


def build_targets_single(targets: list[tuple[float, float, float, float]]) -> TargetMaps:
    heatmap = np.zeros((EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)
    reg = np.zeros((4, EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)
    mask = np.zeros((EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)
    ys = np.arange(EYE_GRID_HEIGHT, dtype=np.float32)[:, None]
    xs = np.arange(EYE_GRID_WIDTH, dtype=np.float32)[None, :]

    for ecx, ecy, bw, bh in targets:
        gx_f = ecx / EYE_STRIDE
        gy_f = ecy / EYE_STRIDE
        gx = int(np.clip(math.floor(gx_f), 0, EYE_GRID_WIDTH - 1))
        gy = int(np.clip(math.floor(gy_f), 0, EYE_GRID_HEIGHT - 1))
        sigma = float(np.clip(math.sqrt(bw * bh) / (EYE_STRIDE * 4.2), 0.75, 2.2))
        gauss = np.exp(-((xs - gx) ** 2 + (ys - gy) ** 2) / (2.0 * sigma * sigma)).astype(np.float32)
        _ = np.maximum(heatmap, gauss, out=heatmap)
        heatmap[gy, gx] = 1.0
        reg[0, gy, gx] = float(np.clip(gx_f - gx, 0.01, 0.99))
        reg[1, gy, gx] = float(np.clip(gy_f - gy, 0.01, 0.99))
        reg[2, gy, gx] = math.log(max(bw / EYE_INPUT_WIDTH, 1e-3))
        reg[3, gy, gx] = math.log(max(bh / EYE_INPUT_HEIGHT, 1e-3))
        mask[gy, gx] = 1.0
    return TargetMaps(heatmap=heatmap, reg=reg, mask=mask)


def sample_train_batch(
    batch_size: int,
    anime_face: BoxDataset,
    anime_head: BoxDataset,
    human_faces: NDArray[np.uint8],
    ade_neg: NDArray[np.uint8],
    rng: np.random.Generator,
    hard_neg_indices: NDArray[np.int64] | None = None,
) -> EyeTrainBatch:
    imgs = np.empty((batch_size, EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, 3), dtype=np.float32)
    hms = np.empty((batch_size, EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)
    regs = np.empty((batch_size, 4, EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)
    masks = np.empty((batch_size, EYE_GRID_HEIGHT, EYE_GRID_WIDTH), dtype=np.float32)

    for row in range(batch_size):
        roll = float(rng.random())
        if roll < 0.34:
            idx = int(rng.integers(0, anime_face.count))
            sample = anime_face.get(idx)
            rendered = render_scene_crop(sample.image, sample.boxes, anime_face.eye_frac, rng, augment=True)
            canvas, tgs = rendered.canvas, rendered.targets
        elif roll < 0.54:
            idx = int(rng.integers(0, anime_face.count))
            sample = anime_face.get(idx)
            bg = ade_neg[int(rng.integers(0, len(ade_neg)))]
            extra_im: NDArray[np.uint8] | None = None
            extra_bx: NDArray[np.float32] | None = None
            if rng.random() < 0.45:
                idx2 = int(rng.integers(0, anime_face.count))
                extra_sample = anime_face.get(idx2)
                extra_im, extra_bx = extra_sample.image, extra_sample.boxes
            rendered = render_distant_scene_in_room(
                sample.image, sample.boxes, anime_face.eye_frac, bg, rng, extra_img=extra_im, extra_boxes=extra_bx
            )
            canvas, tgs = rendered.canvas, rendered.targets
        elif roll < 0.65:
            idx = int(rng.integers(0, anime_head.count))
            sample = anime_head.get(idx)
            rendered = render_scene_crop(sample.image, sample.boxes, anime_head.eye_frac, rng, augment=True)
            canvas = rendered.canvas
            tgs = [tgt for tgt in rendered.targets if tgt[2] >= 10.0 and tgt[3] >= 10.0]
        elif roll < 0.80:
            bg = ade_neg[int(rng.integers(0, len(ade_neg)))]
            n_faces = int(rng.choice([1, 1, 2]))
            rendered = render_human_composite(human_faces, bg, rng, n_faces)
            canvas, tgs = rendered.canvas, rendered.targets
        else:
            if hard_neg_indices is not None and len(hard_neg_indices) > 0 and rng.random() < 0.55:
                bg = ade_neg[int(hard_neg_indices[int(rng.integers(0, len(hard_neg_indices)))])]
            else:
                bg = ade_neg[int(rng.integers(0, len(ade_neg)))]
            canvas = render_hard_negative(bg, rng)
            tgs = []

        if rng.random() < 0.5:
            canvas = canvas[:, ::-1, :].copy()
            tgs = [(EYE_INPUT_WIDTH - ecx, ecy, bw, bh) for ecx, ecy, bw, bh in tgs]

        imgs[row] = canvas / 127.5 - 1.0
        maps = build_targets_single(tgs)
        hms[row] = maps.heatmap
        regs[row] = maps.reg
        masks[row] = maps.mask

    return EyeTrainBatch(images=imgs, heatmaps=hms, regs=regs, masks=masks)


def build_eval_suite(
    anime_face: BoxDataset,
    anime_head: BoxDataset,
    human_faces: NDArray[np.uint8],
    ade_neg: NDArray[np.uint8],
    max_per_set: int = 400,
) -> EvalSuite:
    def prep_box_set(ds: BoxDataset, limit: int) -> BoxEvalSet:
        frames: list[NDArray[np.uint8]] = []
        gts: list[list[tuple[float, float, float, float, float, float]]] = []
        for idx in range(min(limit, ds.count)):
            sample = ds.get(idx)
            ih, iw = sample.image.shape[0], sample.image.shape[1]
            sc = min(EYE_INPUT_WIDTH / iw, EYE_INPUT_HEIGHT / ih)
            nw = max(1, round(iw * sc))
            nh = max(1, round(ih * sc))
            ox = (EYE_INPUT_WIDTH - nw) // 2
            oy = (EYE_INPUT_HEIGHT - nh) // 2
            canvas = np.zeros((EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH, 3), dtype=np.uint8)
            canvas[oy : oy + nh, ox : ox + nw] = np.clip(resize_rgb_np(sample.image, nh, nw), 0, 255).astype(np.uint8)
            row_gts: list[tuple[float, float, float, float, float, float]] = []
            for box in sample.boxes:
                x1 = ox + float(box[0]) * nw
                y1 = oy + float(box[1]) * nh
                x2 = ox + float(box[2]) * nw
                y2 = oy + float(box[3]) * nh
                if x2 - x1 >= MIN_RENDERED_BOX_PX and y2 - y1 >= MIN_RENDERED_BOX_PX:
                    row_gts.append((x1, y1, x2, y2, (x1 + x2) * 0.5, y1 + (y2 - y1) * ds.eye_frac))
            if row_gts:
                frames.append(canvas)
                gts.append(row_gts)
        return BoxEvalSet(frames=frames, gt_boxes=gts)

    af_eval = prep_box_set(anime_face, max_per_set)
    ah_eval = prep_box_set(anime_head, max_per_set)

    rng = np.random.default_rng(2026)
    h_frames: list[NDArray[np.uint8]] = []
    h_gts: list[list[tuple[float, float, float, float, float, float]]] = []
    human_eval_count = min(max_per_set, len(ade_neg)) if len(human_faces) > 0 else 0
    for idx in range(human_eval_count):
        rendered = render_human_composite(human_faces, ade_neg[idx % len(ade_neg)], rng, n_faces=1 + (idx % 2))
        if rendered.targets:
            h_frames.append(np.clip(rendered.canvas, 0, 255).astype(np.uint8))
            h_gts.append(
                [
                    (
                        ecx - bw * 0.5,
                        ecy - bh * HUMAN_FACE_EYE_FRAC,
                        ecx + bw * 0.5,
                        ecy + bh * (1.0 - HUMAN_FACE_EYE_FRAC),
                        ecx,
                        ecy,
                    )
                    for ecx, ecy, bw, bh in rendered.targets
                ]
            )

    neg_frames: list[NDArray[np.uint8]] = []
    for idx in range(min(500, len(ade_neg))):
        neg_frames.append(
            np.clip(resize_rgb_np(ade_neg[idx], EYE_INPUT_HEIGHT, EYE_INPUT_WIDTH), 0, 255).astype(np.uint8)
        )

    return EvalSuite(
        anime_face=af_eval,
        anime_head=ah_eval,
        human=BoxEvalSet(frames=h_frames, gt_boxes=h_gts),
        neg_frames=neg_frames,
    )
