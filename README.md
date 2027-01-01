<p align="center">
  <img src=".github/assets/banner.png" alt="Synthetic Face Tracking" width="100%">
</p>

<p align="center">
  <a href="https://github.com/RealWhyKnot/SyntheticFaceTracking/releases/latest"><img src=".github/assets/download.svg" alt="Download"></a>
  <a href="#install"><img src=".github/assets/install.svg" alt="Install"></a>
  <a href="docs/guide.md"><img src=".github/assets/docs.svg" alt="Settings and troubleshooting"></a>
</p>

Your voice moves your avatar’s mouth, and faces and motion in VRChat guide its eyes.

Synthetic Face Tracking is a local Windows x64 module for [VRCFaceTracking](https://github.com/RealWhyKnot/VRCFaceTracking). You can run both inputs without face-tracking hardware, or enable just one input alongside a hardware tracker.

## Download

Download `SyntheticFaceTracking-Setup-<version>.exe` from [Releases](https://github.com/RealWhyKnot/SyntheticFaceTracking/releases/latest) for the installer and Start menu updater. If you prefer installing inside VRCFaceTracking yourself, grab `SyntheticFaceTracking-<version>.zip` instead and leave it zipped. Each download comes with a `.sha256` checksum and an `.integrity.tsv` manifest.

## Install

1. [Set up VRCFaceTracking and enable OSC in VRChat](https://docs.vrcft.io/docs/intro/getting-started) with a face-tracking avatar.
2. Run `SyntheticFaceTracking-Setup-<version>.exe` and start VRCFaceTracking when Setup finishes.
3. Speak in front of a mirror. If you’re in VR, open SteamVR’s **VR View** or turn on VRChat’s Steadycam and leave that window up on your monitor so the eye tracker can read it.

To check for updates later, open **Update Synthetic Face Tracking** from your Start menu or run a newer installer. Updates verify the release checksums and keep your settings intact. You can also install the `.zip` directly from **Module Registry → Install from .zip** in VRCFaceTracking.

## How it works

Mouth tracking resamples your Windows communications mic (falling back to the default input) to 16 kHz mono and runs a bundled neural model locally on your CPU at 50 Hz. The shipped model drives 28 of 32 mouth and cheek channels from speech, with no personal recordings or per-user calibration.

Eye tracking uses SteamVR’s **VR View** if you have it open, and otherwise uses the VRChat window. It captures a 128 × 72 frame via Windows Graphics Capture or `PrintWindow`, looks for faces and motion, compensates for head turns, blinks, and links speech and smiles to your brows and eyelids. If you’re in SteamVR without **VR View** open, you’ll get one reminder to open **VR View** or turn on Steadycam.

## Settings

Both inputs start enabled. To pick a specific mic, adjust sensitivity, or turn off one input, copy [settings.example.json](settings.example.json) to `%APPDATA%\VRCFaceTracking\SyntheticFaceTracking\settings.json` and restart VRCFaceTracking.

For example, if your headset already tracks eyes, keep only mouth tracking on:

```json
{
  "eye_tracking": false
}
```

See the [settings and troubleshooting guide](docs/guide.md) for every option, manual install paths, and common fixes.

## Privacy

Tracking runs locally on your PC. The VRCFaceTracking module makes no network requests and writes no audio or screenshots to disk. Only the separate **Update Synthetic Face Tracking** tool contacts GitHub Releases when you open it. Muting yourself in VRChat leaves your Windows mic open. Set `mouth_tracking` to `false` or disable the module if you don’t want it listening. Read [docs/privacy.md](docs/privacy.md) for exact details on what each component reads.

## Build from source

Requires Windows x64, the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) (10.0.404), and [PowerShell 7.6 or later](https://github.com/PowerShell/PowerShell/releases). From the repository root:

```powershell
pwsh -File .\package.ps1
```

The first build downloads locked NuGet packages and a SHA-256-verified VRCFaceTracking reference assembly. The module ZIP and `.zip.sha256` checksum appear in `build\`. Pass `-Installer` with Visual Studio C++ build tools and [NSIS 3](https://nsis.sourceforge.io) installed to also build the standalone updater and `SyntheticFaceTracking-Setup-<version>.exe`. Building the module doesn’t need Python.

To retrain the speech model from the BEAT dataset or inspect optional Virtual Desktop recorder sessions, see [docs/model.md](docs/model.md).

## Contributing and security

Open an issue before starting a larger change, and check [CONTRIBUTING.md](CONTRIBUTING.md) for local build and formatting checks. Report security issues privately using [.github/SECURITY.md](.github/SECURITY.md).

## License

Original code and the bundled speech model are licensed under **GPL-3.0-or-later**. See [LICENSE](LICENSE). Third-party libraries, dataset attributions, and artwork licenses are listed in [docs/credits.md](docs/credits.md).
