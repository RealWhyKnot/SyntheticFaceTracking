namespace SyntheticFaceTracking.Updater;

internal sealed record InstallState(
    string ModuleDirectory,
    string InstallDirectory,
    string StagingDirectory,
    ReleaseVersion? InstalledVersion,
    ReleaseChannel InstalledChannel,
    bool ModuleFilesPresent,
    bool IsSetupInstall,
    ReleaseVersion? UpdaterVersion);
