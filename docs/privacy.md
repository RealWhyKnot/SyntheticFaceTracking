# What the module reads

Synthetic Face Tracking runs on your PC. The VRCFaceTracking module makes no network requests and saves no audio or screenshots. It passes facial expression values and eye poses to VRCFaceTracking, which can send them to VRChat and other OSC destinations you’ve set up.

## Microphone

When VRCFaceTracking gives the module control of the mouth, it opens your Windows communications microphone. If there’s no communications device, it tries the default input. You can also choose a microphone by name.

Muting yourself in VRChat doesn’t mute the Windows input. The module can still pick up sounds near the mic, including other people, even with the game closed. To use only the eyes, set `mouth_tracking` to `false`.

## Screen

While the module controls the eyes, it looks for the VRChat window or SteamVR’s VR View. It reads window titles and positions to find the target and see whether another window covers it. If the pointer is visible over the active target, its position can guide the eyes.

Windows desktop duplication provides a frame of the monitor. The module crops that frame to the target on the GPU. Overlapping windows can appear in the crop. If the view is mostly covered or duplication fails, the module asks Windows for an image of the window itself. It analyzes brightness and movement at 128 × 72 pixels.

Set `eye_tracking` to `false` to disable capture. If you set `eye_target_window`, any visible window whose title contains that text can match.

## Settings and logs

The module reads `settings.json` and an optional `model.sftm` from `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking` when it starts. Restart VRCFaceTracking after editing either file. Missing or unreadable settings restore the defaults, which enable both inputs. Check the host log for warnings.

Logs can include microphone names, model names, local paths and device errors. Remove those details before sharing an excerpt. To stop both inputs, disable the module or exit VRCFaceTracking.

## Updater

The standalone **Update Synthetic Face Tracking** program is separate from the tracking module and runs only when you launch it. It doesn’t run in the background or start with VRCFaceTracking.

When you check for updates, it queries `https://api.github.com/repos/RealWhyKnot/SyntheticFaceTracking/releases` over HTTPS with its own version in the `User-Agent` header. When you choose to install an update, it downloads the release’s `.integrity.tsv` manifest and package from GitHub over HTTPS into `%LOCALAPPDATA%\SyntheticFaceTracking\update`, verifies the exact file size and SHA-256 checksum, and installs the verified files.

The installer stores the installed version, channel, and folder paths in `%LOCALAPPDATA%\Programs\SyntheticFaceTracking\install.json` and registers a standard per-user entry in Windows Installed apps.

## Optional recorder

The recorder is a separate program in the source tree. The module ZIP doesn’t include it. Running it explicitly can save microphone audio, Virtual Desktop tracking frames, device details and timing data under `data\sessions` or a folder you choose. Delete those folders and any recorder logs to remove the recordings. The BEAT training command doesn’t read those sessions.
