# Speech model

Everyone gets the same [base model](../src/SyntheticFaceTracking.FaceModule/Models/base.sftm). We trained it on the English half of [BEAT v0.2.1](https://huggingface.co/datasets/haiyangliu0/BEAT/tree/604f5eca9d8dc2e1b8c3ed21045f9e24a7b6d3ff/beat_english_v0.2.1) and distilled teacher predictions across 251 extra voices from LibriSpeech `train-clean-100`. You don't have to record yourself or calibrate a headset. Everything runs locally on your CPU in about 0.34 ms per 20 ms audio chunk without steady-state heap allocations, and the module doesn't train while you play.

Your voice tells the model plenty about jaw opening, lip rounding, and closed-lip consonants like `p`, `b`, and `m`. Silent grins, tongue movements, and sideways glances sound the same as resting your face. Someone else talking loud enough for your mic to hear can still move your avatar's mouth. We've only tested the model on English speech so far.

## How it works

The module takes 16 kHz mono mic audio, turns it into 40 log-mel bands with a 2-second causal mean tracker and frame deltas, and runs two small causal networks packed into one SFTM v3 file (9.48 MiB). One network has three 320-unit GRU layers and the other has three 384-unit GRU layers, each behind a five-step causal convolution. The mel math runs once per 20 ms chunk, both networks step forward, and their raw 32-channel outputs get averaged 50 times a second.

During training, target frames trail speech by 80 ms. At runtime, an 8 ms follow smoother tracks moving speech and a 120 ms release relaxes the mouth after 300 ms of quiet. Whatever lag you notice in VRChat also includes WASAPI buffering and VRCFaceTracking itself. Earlier builds smoothed at 15 ms, and we also tested adaptive velocity smoothing and an energy gate on held-out speakers. Fixed 8 ms tracking beat both the 15 ms and adaptive smoothers on clean and noisy clips without adding extra jitter. Even a gentle `-50 dBFS` energy gate knocked clean correlation down by `0.039` and quiet `-38 dBFS` speech down by `0.084` without stopping a second voice, so we rely on the model's noise training instead.

Eye tracking runs separately on its own thread. It grabs the game window at up to 30 Hz through DXGI without a stale double-buffer frame, drops to 12 Hz GDI capture when another window covers the game, refines face anchors below the pixel grid, and ignores flat screen flashes so they don't look like camera cuts. When mouth and eye tracking are both on, speech and smiles also move the brows and eyelids.

## Test results

English BEAT has 1,945 paired clips across 30 speakers. Our split keeps 22 speakers for training, 4 development speakers (`beat-5`, `beat-7`, `beat-11`, `beat-20`) for picking settings and checkpoints, and 4 untouched test speakers (`beat-4`, `beat-12`, `beat-21`, `beat-28`) that stay out of training, teacher fitting, and model selection. The shipped `base.sftm` trains on the 26 non-test speakers plus LibriSpeech `train-clean-100` pseudo-labels, so all four test speakers stay unseen from start to finish.

Below are the numbers for the exported 16-bit weights across all 318 untouched test clips (`1,894,102` usable frames), along with 95% confidence intervals from 1,000 clip bootstrap resamples.

| Measure | Result | 95% CI |
| --- | ---: | ---: |
| Untouched test clips (4 speakers) | 318 | |
| Usable frames | 1,894,102 | |
| Channels enabled in the module | 26 of 32 | |
| Raw mean correlation (26 enabled) | 0.479 | 0.462 to 0.494 |
| Raw concordance agreement (26 enabled) | 0.367 | 0.350 to 0.383 |
| Raw reach ratio (26 enabled) | 0.751 | 0.728 to 0.772 |
| Raw mean correlation (all 32) | 0.409 | 0.393 to 0.424 |
| Raw jaw open correlation | 0.654 | 0.624 to 0.684 |
| Raw lip funnel correlation | 0.601 | |
| Raw lower lip depress correlation (L / R) | 0.602 / 0.592 | |
| Raw lip pucker correlation | 0.553 | 0.522 to 0.583 |
| Raw mouth close correlation | 0.407 | 0.382 to 0.435 |
| Runtime-shaped + 8 ms follow (26 enabled) | 0.467 corr, 0.297 agree, 1.92 reach | 0.451 to 0.482 corr |

You can check how those numbers are computed in [tools/train.py](../tools/train.py). Each clip gets time-aligned and rest-pose subtracted first, then correlation and concordance are weighted by valid frame count, skipping channels whose clip standard deviation sits at `0.005` or below. All channels carry equal weight in the average. Across the full test set, 16-bit exported weights stay within `0.00019` max (`0.000002` mean) of 32-bit floats.

Any channel under `0.20` test correlation stays turned off: `jawLeft` (`0.090`), `jawRight` (`0.069`), `mouthLeft` (`0.039`), `mouthRight` (`0.045`), `mouthFrownLeft` (`0.199`), and `mouthFrownRight` (`0.182`). Left and right sides stay matched on every disabled pair.

Raw outputs match BEAT's studio amplitude closely (`0.751` reach). Before values reach VRCFaceTracking, `ExpressionShaper` stretches active mouth movement up to `1.92` reach so talking reads clearly on avatars and pushes `mouthClose` past `jawOpen` on `p`, `b`, and `m` closures (`1.51` close-to-jaw ratio on bilabials vs `0.42` on vowels against BEAT TextGrids).

During training, clips get mixed with mic EQ, short room reverb, soft compression, background voices, clicks, colored noise (white, pink, brown), and 50/60 Hz hum with and without harmonics. On synthetic silence, white, pink, and brown noise (`-65` to `-35 dBFS`), and 60 Hz hum, shaped output peaks at `0.012` or lower across enabled channels (`0.047` on `-35 dBFS` clicks). These numbers only measure mouth tracking from audio and say nothing about eye motion or how a specific avatar looks in front of a mirror.

## Train from BEAT

Install [uv](https://docs.astral.sh/uv/) and Python 3.12. The first two commands set up the locked environment and grab about 24 GB of audio, blendshape JSON, and SHA-256-verified TextGrid phone files. Once converted, the clips take roughly 6.4 GB on disk. Re-running the script verifies hashes and skips anything already downloaded.

```powershell
uv sync --locked
uv run --frozen python tools/fetch_beat.py --textgrids
uv run --frozen python tools/train.py --hidden 384 --layers 3 --delay-ms 80
```

Pass `--limit 1` if you just want to test downloading a single clip. Grab the full set before training so all speaker splits are there. Training picks CUDA automatically when present, or you can pass `--device cpu`.

If you want to bundle two to four checkpoints into one SFTM v3 ensemble, run `tools/export.py`:

```powershell
uv run --frozen python tools/export.py data/models/member1.pt data/models/member2.pt --out data/models/base.sftm
```

Training puts `base.pt` (checkpoint), `base.sftm` (module weights), and `base.reference` (up to 20 seconds of test audio and quantized outputs) under `data\models`. Leave that audio clip and the BEAT dataset out of any release archive.

## Try a different model

Close VRCFaceTracking first, then drop a compatible SFTM v2 single-model or SFTM v3 ensemble file at `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking\model.sftm` (make the folder if it isn't there) and start VRCFaceTracking again. If the file can't be read or doesn't match, you'll see a warning in the log and the module will load its built-in weights instead. Delete the override and restart whenever you want to go back.

## Optional session recorder

The recorder is a separate Windows program for collecting paired Virtual Desktop face data and microphone audio. The BEAT trainer ignores these sessions. Only record when everyone within earshot agrees.

Enable **Forward tracking data to PC** in Virtual Desktop. From the repository root, list mics and check the connection before starting a session.

```powershell
.\run_recorder.ps1 -ListDevices
.\run_recorder.ps1 -Probe
.\run_recorder.ps1 -Device "Virtual Desktop"
```

Replace the device name with yours or omit `-Device` to use the default. Press Ctrl+C to stop. If you used `-Hidden`, run `.\run_recorder.ps1 -Stop` with the same `-DataDir` you used to start it.

Look in `data\sessions` for each session's `audio.wav`, `frames.bin`, `audio_sync.bin` and `session.json`. Run `uv run --frozen python tools/inspect_session.py` to check timing and data quality.

[Dataset credits and licenses](credits.md) · [Privacy](privacy.md) · [Back to setup](../README.md)
