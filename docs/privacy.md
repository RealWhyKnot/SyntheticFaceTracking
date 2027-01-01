# What the module reads

Synthetic Face Tracking runs on your PC. The VRCFaceTracking module makes no network requests and saves no audio or screenshots. It passes facial expression values and eye poses to VRCFaceTracking, which can send them to VRChat and other OSC destinations you've set up.

## Microphone

When VRCFaceTracking gives the module control of the mouth, it opens your Windows communications microphone. If there's no communications device, it tries the default input. You can also choose a microphone by name.

Muting yourself in VRChat doesn't mute the Windows input. The module can still pick up sounds near the mic, including other people, even with the game closed. To use only the eyes, set `mouth_tracking` to `false`.

## Screen

With eye tracking on, the module grabs SteamVR's VR View (checking that it belongs to `vrmonitor` or `vrcompositor`) before falling back to VRChat. It only checks window titles, class names, process names, and client bounds, and never touches your cursor.

Capture uses Windows Graphics Capture with cursor capture turned off, crops to the client rectangle, and downscales to 128 × 72 pixels on the GPU. On older Windows builds, or if Windows Graphics Capture fails, it falls back to `PrintWindow` on that same window. Your desktop and other windows aren't captured, and no images are written to disk.

When SteamVR (`vrserver`) is already up, the eye module reads head rotation speed and controller positions from OpenVR so head turns and your own hands don't throw your gaze off. It won't start SteamVR or touch VR settings by itself. If you're in SteamVR without VR View open, it shows a single reminder per session, and only flips SteamVR's `showMirrorView` setting if you click **Open SteamVR VR View**.

Set `eye_tracking` to `false` to turn capture off. Setting `eye_target_window` lets it match any visible window whose title contains that text.

## Settings and logs

Upon loading the module searches for `settings.json` and optional `model.sftm` or `voice_emotion.sftm` files in `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking`. If you check **Don't show this again** on the VR View reminder, it saves that choice into the same directory in `prompt_state.json`. Changes to `settings.json` or model files do not take effect until you restart VRCFaceTracking. If `settings.json` is not present or readable it defaults to both inputs on with a warning in the log.

Logs can include microphone names, model names, local paths and device errors. Remove those details before sharing an excerpt. To stop both inputs, disable the module or exit VRCFaceTracking.

## Updater

**Update Synthetic Face Tracking** is a standalone tool. VRCFaceTracking doesn't run it in the background; it only starts when you open it yourself.

When you check for updates, the updater asks GitHub (`https://api.github.com/repos/RealWhyKnot/SyntheticFaceTracking/releases`) for the release list over HTTPS, sending its version in `User-Agent`. If you choose to install an update, it downloads the release archive and `.integrity.tsv` manifest to `%LOCALAPPDATA%\SyntheticFaceTracking\update`, verifies the size and SHA-256 checksum of each file, and copies the files into place.

The installer writes the installed version, channel, and folder paths to `%LOCALAPPDATA%\Programs\SyntheticFaceTracking\install.json` and registers a per-user entry in Windows Installed apps.

## Optional recorder

The recorder is a separate tool in the source tree that isn't packaged in the module ZIP file. When you run it directly, it will record mic audio, face frames from Virtual Desktop, device information, and timestamps to `data\sessions` or any other directory you specify. Deleting these folders and log files will delete the recordings. The BEAT training scripts don't use these files.
