# What the module reads

Synthetic Face Tracking runs on your PC. The VRCFaceTracking module makes no network requests and saves no audio or screenshots. It passes facial expression values and eye poses to VRCFaceTracking, which can send them to VRChat and other OSC destinations you've set up.

## Microphone

When VRCFaceTracking gives the module control of the mouth, it opens your Windows communications microphone. If there's no communications device, it tries the default input. You can also choose a microphone by name.

Muting yourself in VRChat doesn't mute the Windows input. The module can still pick up sounds near the mic, including other people, even with the game closed. To use only the eyes, set `mouth_tracking` to `false`.

## Screen

When eye tracking is on, the module looks for the VRChat window or SteamVR's VR View by reading window titles and client rectangles. It doesn't read or track your mouse pointer.

Capture uses Windows Graphics Capture with cursor capture turned off, crops to the client rectangle, and downscales to 128 × 72 pixels on the GPU. On older Windows builds, or if Windows Graphics Capture fails, it falls back to `PrintWindow` on that same window. Your desktop and other windows aren't captured, and no images are written to disk.

If SteamVR (`vrserver`) is already running, the eye module reads headset rotation speed and hand controller positions from OpenVR to steady gaze during head motion and keep your own hands from pulling your eyes away. It doesn't launch SteamVR or change any VR settings.

Set `eye_tracking` to `false` to turn capture off. Setting `eye_target_window` lets it match any visible window whose title contains that text.

## Settings and logs

When loading, the module will look for a `settings.json` file and optional override weight files `model.sftm` or `voice_emotion.sftm` in `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking`. Any modifications to these files will not be recognized until you restart VRCFaceTracking. If the settings file doesn't exist or fails to parse, it will revert to the default values (both inputs on) and a warning will be logged.

Logs can include microphone names, model names, local paths and device errors. Remove those details before sharing an excerpt. To stop both inputs, disable the module or exit VRCFaceTracking.

## Updater

**Update Synthetic Face Tracking** is a standalone tool. VRCFaceTracking doesn't run it in the background; it only starts when you open it yourself.

When you check for updates, the updater asks GitHub (`https://api.github.com/repos/RealWhyKnot/SyntheticFaceTracking/releases`) for the release list over HTTPS, sending its version in `User-Agent`. If you choose to install an update, it downloads the release archive and `.integrity.tsv` manifest to `%LOCALAPPDATA%\SyntheticFaceTracking\update`, verifies the size and SHA-256 checksum of each file, and copies the files into place.

The installer writes the installed version, channel, and folder paths to `%LOCALAPPDATA%\Programs\SyntheticFaceTracking\install.json` and registers a per-user entry in Windows Installed apps.

## Optional recorder

The recorder is a separate tool in the source tree that isn't packaged in the module ZIP file. When you run it directly, it will record mic audio, face frames from Virtual Desktop, device information, and timestamps to `data\sessions` or any other directory you specify. Deleting these folders and log files will delete the recordings. The BEAT training scripts don't use these files.
