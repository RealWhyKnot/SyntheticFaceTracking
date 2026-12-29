from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

PHONES = (
    "SIL",
    "AA",
    "AE",
    "AH",
    "AO",
    "AW",
    "AY",
    "B",
    "CH",
    "D",
    "DH",
    "EH",
    "ER",
    "EY",
    "F",
    "G",
    "HH",
    "IH",
    "IY",
    "JH",
    "K",
    "L",
    "M",
    "N",
    "NG",
    "OW",
    "OY",
    "P",
    "R",
    "S",
    "SH",
    "T",
    "TH",
    "UH",
    "UW",
    "V",
    "W",
    "Y",
    "Z",
    "ZH",
)
PHONE_COUNT = len(PHONES)
PHONE_INDEX = {phone: index for index, phone in enumerate(PHONES)}
BILABIAL_IDS = frozenset({PHONE_INDEX["P"], PHONE_INDEX["B"], PHONE_INDEX["M"]})

EMOTIONS = (
    "neutral",
    "happy",
    "anger",
    "sadness",
    "contempt",
    "surprise",
    "fear",
    "disgust",
)
EMOTION_COUNT = len(EMOTIONS)
EMOTION_RANGES = (
    (1, 64, 0),
    (65, 72, 1),
    (73, 80, 2),
    (81, 86, 3),
    (87, 94, 4),
    (95, 102, 5),
    (103, 110, 6),
    (111, 118, 7),
)
SILENCE_MARKERS = frozenset({"", "SIL", "SP", "SPN"})
STRESS_DIGITS = re.compile(r"\d")


def parse_emotion(clip_stem: str) -> int:
    parts = clip_stem.split("_")
    if len(parts) < 4:
        return 0
    try:
        clip_type = int(parts[2])
        script_index = int(parts[3])
    except ValueError:
        return 0
    if clip_type != 0:
        return 0
    for low, high, emotion_id in EMOTION_RANGES:
        if low <= script_index <= high:
            return emotion_id
    return 0


def parse_textgrid_phones(text: str) -> list[tuple[float, float, str]]:
    lines = [line.strip() for line in text.splitlines()]
    in_phones = False
    intervals: list[tuple[float, float, str]] = []
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("item ["):
            in_phones = False
        elif line.startswith("name = "):
            tier_name = line.split("=", 1)[1].strip().strip('"').casefold()
            in_phones = tier_name == "phones"
        elif (
            in_phones
            and line.startswith("xmin = ")
            and index + 2 < len(lines)
            and lines[index + 1].startswith("xmax = ")
            and lines[index + 2].startswith("text = ")
        ):
            try:
                start = float(line.split("=", 1)[1])
                end = float(lines[index + 1].split("=", 1)[1])
                symbol = lines[index + 2].split("=", 1)[1].strip().strip('"')
                if math.isfinite(start) and math.isfinite(end):
                    intervals.append((start, end, symbol))
            except ValueError:
                pass
            index += 2
        index += 1
    return intervals


def frame_phones(path: Path, frames: int, lookahead: int, face_rate: int = 50) -> NDArray[np.int16]:
    labels = np.zeros(frames, dtype=np.int16)
    if not path.is_file():
        return labels
    intervals = parse_textgrid_phones(path.read_text(encoding="utf-8", errors="ignore"))
    for start, end, raw_symbol in intervals:
        base = STRESS_DIGITS.sub("", raw_symbol).upper().strip()
        if base in SILENCE_MARKERS:
            continue
        phone_id = PHONE_INDEX.get(base)
        if phone_id is None:
            continue
        first = max(0, round(start * face_rate) + lookahead)
        last = min(frames, round(end * face_rate) + lookahead)
        if last > first:
            labels[first:last] = phone_id
    return labels
