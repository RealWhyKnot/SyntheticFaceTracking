# Using Synthetic Face Tracking

## Install

1. On a Windows x64 PC, [set up VRCFaceTracking and enable OSC](https://docs.vrcft.io/docs/intro/getting-started). Use an avatar with face tracking support.
2. Open **Module Registry** in VRCFaceTracking and choose **Install from .zip**.
3. Select `SyntheticFaceTracking-<version>.zip` and restart VRCFaceTracking.
4. Check that **Synthetic Face Tracking** appears. Keep VRChat or SteamVR’s **VR View** visible on your desktop.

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
| `eye_target_window` | `null` | Finds VRChat, then SteamVR’s VR View. A title fragment overrides this search. Use a distinctive name to avoid capturing another window. |

The host decides which module supplies each input. If you have hardware tracking, assign the inputs in VRCFaceTracking or turn off the matching option above. When the host stops using an input, the module releases it.

## Troubleshooting

**The ZIP won’t install.** Open it in File Explorer. You should see `SyntheticFaceTracking.dll` and `module.json` at the top level. If you see a folder full of source files, download the module ZIP from **Releases**.

**The mouth stays still.** Look for `using the base model, 28 of 32 mouth channels` in the VRCFaceTracking log. Check that Windows allows desktop apps to access the microphone and that its input meter moves when you speak. A named mic that goes missing gets another try every five seconds. Clear the name to use the Windows default.

**The eyes look in the wrong direction.** Keep the game visible and move other windows out of the way. The eyes can follow the mouse pointer over a menu. Fast camera turns, mirrors, particles and moving backgrounds can also draw their attention. Try a lower `eye_sensitivity`.

**The host shows movement but the avatar doesn’t.** Check that OSC is enabled in VRChat and that the avatar supports the parameters you’re sending. Try an avatar you know works with VRCFaceTracking.

## Update or remove

Install a newer ZIP the same way. Settings live outside the module folder, so updates leave them in place.

For a manual install, exit VRCFaceTracking, create the folder below and extract the contents of the ZIP directly into it. Restart the host.

```text
%APPDATA%\VRCFaceTracking\CustomLibs\f5a7c3d2-6b1e-4c8f-9a40-2e7d81b6c935\
```

To uninstall, remove the module in VRCFaceTracking or close it and delete only that folder. You can also delete `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking` if you no longer need your settings or custom model.
