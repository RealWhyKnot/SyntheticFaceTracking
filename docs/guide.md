# Using Synthetic Face Tracking

## Install

1. On a Windows x64 PC, [set up VRCFaceTracking and enable OSC](https://docs.vrcft.io/docs/intro/getting-started). Use an avatar with face tracking support.
2. Run `SyntheticFaceTracking-Setup-<version>.exe` from [Releases](https://github.com/RealWhyKnot/SyntheticFaceTracking/releases/latest). If VRCFaceTracking is open, Setup offers to close it first.
3. Start VRCFaceTracking and check that **Synthetic Face Tracking** shows up. On Desktop, keep the VRChat window up; in VR, open SteamVR’s **VR View** or turn on VRChat’s Steadycam.

If you’d rather install the ZIP yourself, open **Module Registry** in VRCFaceTracking, choose **Install from .zip**, select `SyntheticFaceTracking-<version>.zip`, and restart VRCFaceTracking.

In a VRChat mirror, say “oh” and “ee” to see your lips change shape. Face a moving avatar, then look at a still scene. The eyes should settle once the movement stops.

The module estimates expressions and gaze. It can miss a silent smile or look at a passing avatar before you do. It can also hear your mic while you’re muted in VRChat. [What the module reads](privacy.md)

## Settings

With VRCFaceTracking closed, open `%APPDATA%\VRCFaceTracking` in File Explorer. Create a folder named `SyntheticFaceTracking` if it’s missing. Copy [settings.example.json](../settings.example.json) there, rename it to `settings.json` and edit it in a text editor. Make sure Windows hasn’t added `.txt`.

You can leave out any setting you want to keep at its default. For example, if your headset tracks your eyes, this is the entire file for mouth movement only.

```json
{
  "eye_tracking": false
}
```

To use only the eyes, save `{"mouth_tracking": false}` instead. Restart VRCFaceTracking after each change. Check the log for a settings warning. If the file is missing or unreadable, both inputs default to on.

| Setting | Default | What it does |
| --- | --- | --- |
| `microphone` | `null` | Uses the Windows communications mic, then the default input. A name such as `"Virtual Desktop"` selects the first active mic with that text in its name, ignoring case. |
| `mouth_tracking` | `true` | Set to `false` to keep the module from opening the microphone. |
| `expression_strength` | `1.0` | Scales expressions, including the response around the eyes. Range 0.5 to 2.0. |
| `eye_tracking` | `true` | Set to `false` to stop screen capture and synthetic eye movement. |
| `eye_sensitivity` | `1.0` | Sets how far the eyes turn. Range 0.25 to 2.0. |
| `eye_idle_look` | `true` | Allows occasional glances in a still scene. |
| `eye_target_window` | `null` | Uses SteamVR’s VR View whenever it’s open, then falls back to VRChat. A title fragment overrides this search. Use a distinctive name to avoid capturing another window. |
| `eye_vr_view_prompt` | `null` | Shows a one-time reminder in VR when capturing VRChat without SteamVR’s VR View open, until dismissed. Set to `false` to turn it off, or `true` to show it again after dismissing. |

The host decides which module supplies each input. If you have hardware tracking, assign the inputs in VRCFaceTracking or turn off the matching option above. When the host stops using an input, the module releases it.

## Troubleshooting

**The ZIP won’t install.** Open it in File Explorer. You should see `SyntheticFaceTracking.dll` and `module.json` at the top level. If you see a folder full of source files, download the module ZIP from **Releases**.

**The mouth stays still.** Look for `using the base model, 26 of 32 mouth channels` in the VRCFaceTracking log. Check that Windows allows desktop apps to access the microphone and that its input meter moves when you speak. A named mic that goes missing gets another try every five seconds. Clear the name to use the Windows default.

**The eyes look in the wrong direction.** In VR, open SteamVR’s **VR View** or turn on VRChat’s Steadycam, because the default VRChat desktop window gives much worse eye tracking. Keep the captured window visible and move other windows out of the way. Fast camera turns, mirrors, particles and moving backgrounds can also draw their attention. Try a lower `eye_sensitivity`.

**The host shows movement but the avatar doesn’t.** Check that OSC is enabled in VRChat and that the avatar supports the parameters you’re sending. Try an avatar you know works with VRCFaceTracking.

## Update or remove

Open **Update Synthetic Face Tracking** from your Start menu to check GitHub Releases for a newer version. The updater verifies the download size and SHA-256 checksum against the release’s `.integrity.tsv` manifest, offers to close VRCFaceTracking if it’s open, and updates both the module and itself. You can switch between the stable and beta channels from the up-to-date dialog or pass `--check`, `--update`, or `--channel beta` on the command line.

Settings live outside the module folder, so updates leave them in place. You can also update by running a newer Setup file or installing a newer ZIP in VRCFaceTracking.

For a manual install, exit VRCFaceTracking, create the folder below, and extract the contents of the ZIP directly into it. Restart the host.

```text
%APPDATA%\VRCFaceTracking\CustomLibs\f5a7c3d2-6b1e-4c8f-9a40-2e7d81b6c935\
```

To uninstall, open **Installed apps** in Windows Settings and remove **Synthetic Face Tracking**. The uninstaller removes the module and updater and asks whether to keep or delete `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking`. If you installed manually from a ZIP, remove the module in VRCFaceTracking or close it and delete only the `CustomLibs\f5a7c3d2-6b1e-4c8f-9a40-2e7d81b6c935` folder.
