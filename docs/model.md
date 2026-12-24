# Speech model

The same [base model](../src/SyntheticFaceTracking.FaceModule/Models/base.sftm) ships to everyone. It learned from the English portion of [BEAT v0.2.1](https://huggingface.co/datasets/haiyangliu0/BEAT/tree/604f5eca9d8dc2e1b8c3ed21045f9e24a7b6d3ff/beat_english_v0.2.1). It uses no personal recordings or headset calibration. The module runs it locally on the CPU and doesn’t train while you play.

Speech gives good clues about when your jaw opens and your lips round. A quiet grin, a tongue movement or a sideways glance can sound exactly like doing nothing. Background voices can move your avatar’s mouth. The model has only been evaluated on English speech.

## How it works

The model takes 16 kHz mono audio and predicts 32 mouth and cheek values 50 times a second. A five-step causal convolution feeds three gated recurrent layers with 320 units each. The training targets let the face trail speech by 80 ms. The delay you see in VRChat also depends on audio buffering, smoothing and the host.

The eye system works separately. It looks for faces and motion in the game window and compensates for camera movement. When both inputs are active, speech and smiles also affect the brows and eyelids.

## Validation

The English download has 1,945 paired clips from 30 speakers. Training reserves speakers 5, 12, 20 and 28 to select a checkpoint. The results below come from those same four speakers, so they describe validation performance. There was no separate test group.

| Measure | Result |
| --- | ---: |
| Validation clips | 132 |
| Usable frames | 820,519 |
| Mean correlation across 32 channels | 0.424 |
| Jaw open | 0.613 |
| Lip pucker | 0.639 |
| Channels enabled in the module | 28 |

These numbers come from a CPU evaluation in PyTorch with the exported matrix precision. The [scoring code](../tools/train.py) measures correlation within each clip after time alignment and rest-pose correction. It weights each result by valid frame count and ignores channels with a standard deviation of 0.005 or less in that clip. The overall mean gives each channel equal weight. Scores rounded in the original export can differ by about 0.002.

The module leaves channels below 0.20 off. Those are `jawLeft`, `jawRight`, `mouthLeft` and `mouthRight`. These scores measure how closely movement follows the recording. They say nothing about the eye system or what an avatar looks like in a mirror.

## Train from BEAT

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. The first two commands below install the locked packages and fetch about 24 GB of audio and motion data. The converted clips take about 6.4 GB on disk. The downloader checks file hashes and skips completed clips on the next run.

```powershell
uv sync --locked
uv run --frozen python tools/fetch_beat.py
uv run --frozen python tools/train.py --hidden 320 --layers 3 --delay-ms 80
```

To try just the download, add `--limit 1`. Fetch the full set before training so the validation speakers are present. The trainer uses CUDA when available. Add `--device cpu` to run on the CPU.

The command above matches the shipped architecture. Different training runs can produce different weights. Under `data\models`, you’ll find `base.pt` (checkpoint), `base.sftm` (module weights) and `base.reference` (up to 20 seconds of validation audio and predictions). Keep that audio and the downloaded dataset out of release archives.

## Try a different model

Exit VRCFaceTracking. Copy a compatible SFTM v2 export to `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking\model.sftm`. Create the folder if needed, then start VRCFaceTracking again. An unreadable or incompatible file produces a warning and the module loads its built-in model. Remove the override and restart to switch back.

## Optional session recorder

The recorder is a separate Windows program for collecting paired Virtual Desktop face data and microphone audio. The BEAT trainer ignores these sessions. Only record when everyone within earshot agrees.

Enable **Forward tracking data to PC** in Virtual Desktop. From the repository root, list mics and check the connection before starting a session.

```powershell
.\run_recorder.ps1 -ListDevices
.\run_recorder.ps1 -Probe
.\run_recorder.ps1 -Device "Virtual Desktop"
```

Replace the device name with yours or omit `-Device` to use the default. Press Ctrl+C to stop. If you used `-Hidden`, run `.\run_recorder.ps1 -Stop` with the same `-DataDir` you used to start it.

Look in `data\sessions` for each session’s `audio.wav`, `frames.bin`, `audio_sync.bin` and `session.json`. Run `uv run --frozen python tools/inspect_session.py` to check timing and data quality.

[Dataset credits and licenses](credits.md) · [Privacy](privacy.md) · [Back to setup](../README.md)
