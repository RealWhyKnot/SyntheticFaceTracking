from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from output import atomic_output
from phonemes import parse_emotion
from session_format import EXPRESSION_COUNT, SAMPLE_RATE

if TYPE_CHECKING:
    from pathlib import Path

FACE_RATE = 50
SAMPLES_PER_FRAME = SAMPLE_RATE // FACE_RATE

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


@dataclass
class Clip:
    speaker: str
    audio: NDArray[np.int16]
    face: FloatArray
    valid: BoolArray
    channels: BoolArray
    stem: str = ""
    phones: NDArray[np.int16] | None = None
    emotion: int = 0

    def __post_init__(self) -> None:
        frames = len(self.face)
        if self.face.shape != (frames, EXPRESSION_COUNT) or self.channels.shape != (EXPRESSION_COUNT,):
            raise ValueError(f"face has shape {self.face.shape}, channels {self.channels.shape}")
        if len(self.valid) != frames or len(self.audio) != frames * SAMPLES_PER_FRAME:
            raise ValueError(f"{len(self.audio)} samples and {len(self.valid)} flags do not fit {frames} face rows")


def save_clip(path: Path, clip: Clip) -> None:
    with atomic_output(path) as stream:
        np.savez_compressed(
            stream,
            speaker=np.array(clip.speaker),
            audio=clip.audio,
            face=clip.face.astype(np.float16),
            valid=clip.valid,
            channels=clip.channels,
        )


def load_clip(path: Path) -> Clip:
    with np.load(path, allow_pickle=False) as data:
        return Clip(
            speaker=str(data["speaker"]),
            audio=data["audio"],
            face=data["face"].astype(np.float32),
            valid=data["valid"],
            channels=data["channels"],
            stem=path.stem,
            emotion=parse_emotion(path.stem),
        )
