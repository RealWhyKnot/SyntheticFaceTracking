# Contributing

Please open an issue before starting a larger change. A short description of what you want your avatar to do is enough to start the discussion.

For tracking bugs, include the Windows, VRCFaceTracking and module versions, which inputs you use and a few steps to reproduce the problem. Say whether you can see the movement in the host, in VRChat or in both. Leave out recordings, screenshots of private worlds, usernames, full logs and device IDs. [Report security problems privately](.github/SECURITY.md).

## Build

Use Windows x64, the [.NET 10 SDK](https://dotnet.microsoft.com/download/dotnet/10.0) (10.0.404) and [PowerShell 7.6 or later](https://github.com/PowerShell/PowerShell/releases). From the repository root, run

```powershell
pwsh -File .\package.ps1
```

The first build downloads the locked NuGet packages and a [reference assembly](docs/credits.md#vrcfacetracking) whose SHA-256 is checked on every build. The ZIP includes the speech model and audio libraries. It doesn’t need Python.

You’ll find the ZIP and a `.zip.sha256` file in `build\`. To also compile the Native AOT updater and build `SyntheticFaceTracking-Setup-<version>.exe`, install Visual Studio C++ build tools and [NSIS 3](https://nsis.sourceforge.io), then run `pwsh -File .\package.ps1 -Installer`. Follow the [install guide](docs/guide.md#install) to try it.

## Checks

To compile the whole solution and check formatting, run

```powershell
dotnet build SyntheticFaceTracking.slnx -c Release -p:RestoreLockedMode=true
dotnet format SyntheticFaceTracking.slnx --verify-no-changes --no-restore
```

The solution also builds the standalone updater and the optional recorder. Building them won’t check the network or start a recording.

For changes to capture or tracking, try each input on its own and both together. Check that the module releases a disabled input and recovers after a device disconnect. Describe what you checked in the pull request.

For [training tools](docs/model.md#train-from-beat), also run `uv run ruff check tools` and `uv run pyright --warnings tools`. Keep recordings, datasets, checkpoints and personal settings out of the change.
