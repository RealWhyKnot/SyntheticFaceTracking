# Models and accuracy

The DLL comes with 3 built-in neural models: a speech-to-mouth model (`base.sftm`, 9.48 MiB), a voice emotion model (`voice_emotion.sftm`, 2.94 MiB) and a 128 x 72 face detector for eye tracking (`eye_face.sfed`, 77.8 KiB). There is no voice enrollment or headset calibration. Everything is done on your CPU, and nothing is training in the background while you play.

Your voice tells the module a lot about jaw opening, lip rounding, closed-lip sounds like `p`, `b`, and `m`, and emotional tone across eight voice states. Silent grins, tongue movement, and sideways glances sound the same as resting your face. Someone talking loud enough for your mic to pick up can still move your avatar's mouth. So far we've only tested English speech.

## How the pipeline works

The mouth tracker receives 16kHz mono mic audio in 20ms chunks. It converts the audio to 40 log-mel bands with a 2s causal mean tracker and frame deltas. These features are processed through two small causal GRU networks in `base.sftm` (one with 3x320 units and the other 3x384 units, both preceded by 5 frame causal convolution). The 32 raw mouth outputs from these networks are averaged 50 times per second. During training, GRU hidden state is passed between adjacent chunks. We add in band-limited denoiser residual noise to keep long sessions consistent and have a clean mouth close on pauses.

The mouth shapes are lagging the sound by 80 ms for training. For runtime there is an 8 ms follow smoother and a 120 ms release to relax the mouth after 300 ms of silence. The additional delay that you might experience in VRChat is coming from the WASAPI buffer and VRCFaceTracking itself.

The voice emotion model (`voice_emotion.sftm`) also reads the same 20 ms blocks of audio on the side, running through a speech-gated gain tracker and causal mean tracker before hitting two 224-unit two-layer GRU models with 5- and 7-frame convolutions. Those two networks score arousal alongside eight vocal states (`neutral`, `happy`, `angry`, `sad`, `contempt`, `surprise`, `fear` and `disgust`). A runtime gate keeps everyday neutral speech calm. If your voice has strong emotion, these scores control brow movement, eye squint and widening, pupil size, and light cheek or mouth expressions.

Eye tracking happens on a separate thread and only captures SteamVR's VR View (when open) or the VRChat window using Windows Graphics Capture with cursor capture turned off. If WGC doesn't work (or isn't supported by your version of Windows), it'll try to use `PrintWindow` for that window instead. It crops the captured frame to the client rectangle and downsamples it to 128 × 72 on the GPU, so the rest of your desktop, other windows, and mouse aren't captured. `eye_face.sfed` finds faces of people and avatars in ~1.1 ms on the CPU. If SteamVR is already running, OpenVR headset rotation speed and controller positions are used to smooth gaze when slowly moving your head, blink naturally when quickly moving your head, and keep your own hands from stealing gaze focus.

## Mouth tracking benchmarks

English BEAT v0.2.1 contains 1,945 clips across 30 speakers. Four speakers (`beat-4`, `beat-12`, `beat-21`, and `beat-28`) stay completely held out from training, teacher fitting, and checkpoint selection. The bundled `base.sftm` trains on the remaining 26 BEAT speakers along with teacher pseudo-labels over 251 LibriSpeech `train-clean-100` speakers.

Below are the numbers for the exported 16-bit weights across all 318 untouched test clips (`1,894,102` usable frames), along with 95% confidence intervals from 1,000 clip bootstrap resamples.

| Measure | Result | 95% CI |
| --- | ---: | ---: |
| Untouched test clips (4 speakers) | 318 | |
| Usable frames | 1,894,102 | |
| Channels enabled in the module | 26 of 32 | |
| Raw mean correlation (26 enabled) | 0.471 | 0.453 to 0.486 |
| Raw concordance agreement (26 enabled) | 0.350 | 0.332 to 0.369 |
| Raw reach ratio (26 enabled) | 0.656 | 0.632 to 0.678 |
| Raw mean correlation (all 32) | 0.405 | 0.389 to 0.419 |
| Raw jaw open correlation | 0.655 | 0.626 to 0.686 |
| Raw lip funnel correlation | 0.598 | 0.574 to 0.616 |
| Raw lower lip depress correlation (L / R) | 0.597 / 0.588 | |
| Raw lip pucker correlation | 0.545 | 0.514 to 0.574 |
| Raw mouth close correlation | 0.432 | 0.405 to 0.460 |
| Runtime-shaped + 8 ms follow (26 enabled) | 0.454 corr, 0.324 agree, 1.49 reach | 0.437 to 0.470 corr |
| 12-min continuous streaming max drift | 0.0068 (0.0026 mean frame diff) | |
| Post-speech silence / `-58 dBFS` bandpass residual | 0.0010 / 0.0001 max raw | |

These values all come from [tools/train.py](../tools/train.py), with time-alignment, rest-pose subtraction, and weighting by valid frame count for each clip, skipping any channel with a clip standard deviation of `0.005` or lower. The exported 16-bit weights for sampled test clips are within `0.00014` max (`0.000003` mean) of full 32-bit floats.

Any channel that scores below `0.20` correlation on the test set is turned off, and left/right pairs are always switched together. That disables `jawLeft` (`0.112`), `jawRight` (`0.086`), `mouthLeft` (`0.057`), `mouthRight` (`0.087`), `mouthFrownLeft` (`0.192`), and `mouthFrownRight` (`0.181`).

## Voice emotion benchmarks

The model `voice_emotion.sftm` was distilled offline from a WavLM-Base+ teacher using 22 speakers from BEAT (all 8 emotions), 73 speakers from CREMA-D (6 emotions), 260 conversational speakers from MELD (7 emotions), and 251 speakers from LibriSpeech. Model checkpoints were chosen based on the held-out dev speakers from BEAT, CREMA-D, and MELD.

| Measure | Result |
| --- | ---: |
| BEAT 4-speaker test (318 clips, raw 8-class) | 0.537 macro-F1, 70.8% weighted acc, 7.1% neutral FP |
| BEAT 4s clip after 10s silence (raw 8-class) | 0.500 macro-F1, 60.4% weighted acc |
| CREMA-D 9-speaker test (738 clips, raw 6-class) | 0.446 macro-F1, 46.8% balanced acc |
| MELD 100-speaker test (1,809 clips, raw 7-class) | 0.158 macro-F1 (0.460 neutral, 0.300 angry, 0.229 happy) |
| Gated BEAT top-1 on expressive clips (20s / 4s post-silence) | 67.6% / 60.3% (0.620 peak strength) |
| Gated BEAT neutral mean strength (20s / 4s post-silence) | 0.168 / 0.113 |
| 12-min continuous streaming probability drift | 0.0050 mean (0.0128 max) |
| Room noise up to `-38 dBFS` | >94.7% neutral, 0.000 gated |

Per-class BEAT F1 scores are `0.811` neutral, `0.581` happy, `0.563` angry, `0.556` surprise, `0.556` fear, `0.514` disgust, `0.429` contempt, and `0.286` sad. On CREMA-D, `angry` reaches `0.653` and `sad` reaches `0.444`.

## Eye face detector benchmarks

The table below shows exported 16-bit results at the default `0.50` score threshold on held-out 16:9 anime and human test sets, 500 person-free ADE20K rooms, and synthetic VR distractors:

| Measure | Result |
| --- | ---: |
| Anime faces (`>= 16 px` height) recall | 83.4% |
| Anime faces (`>= 12 px` height) recall | 79.1% |
| Anime face precision / eye-line error | 93.0% / 1.28 px |
| Human faces (with & without masks) recall / precision | 91.4% / 99.4% |
| Empty ADE20K rooms false-positive rate | 2.60% (1.80% at 0.55) |
| Synthetic VR distractor false-positive rate | 1.60% (0.80% at 0.55) |
| CPU time / steady-state heap allocations | ~1.1 ms / 0 bytes |

## Training and custom weights

Install [uv](https://docs.astral.sh/uv/) and Python 3.12, sync the locked environment, and fetch BEAT before running the trainers:

```powershell
uv sync --locked
uv run --frozen python tools/fetch_beat.py --textgrids
uv run --frozen python tools/train.py --hidden 384 --layers 3 --delay-ms 80
uv run --frozen python tools/train_eye.py --steps 12000
uv run --frozen python tools/train_emotion.py --steps 8000 --members 2
```

If you want to try out custom weights without having to rebuild the DLL, just quit out of VRCFaceTracking first, and then you can copy a compatible SFTM v2 or v3 file to `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking\model.sftm` (for mouth) or `voice_emotion.sftm` (for emotion), and then delete it and restart VRCFaceTracking when you want to revert back to the built-in weights.

## Optional session recorder

The recorder is a separate Windows program for collecting paired Virtual Desktop face data and microphone audio. BEAT training ignores these sessions. Only record when everyone within earshot agrees.

Enable **Forward tracking data to PC** in Virtual Desktop, then list devices and test the link from the repo root:

```powershell
.\run_recorder.ps1 -ListDevices
.\run_recorder.ps1 -Probe
.\run_recorder.ps1 -Device "Virtual Desktop"
```
