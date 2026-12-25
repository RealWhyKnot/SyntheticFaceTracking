namespace SyntheticFaceTracking.Updater;

internal sealed record UpdaterOptions(
    UpdaterCommand Command,
    ReleaseChannel? ChannelOverride,
    bool ForceZip,
    bool ForceInstall,
    bool AssumeYes,
    bool Silent,
    bool CloseHost,
    bool RelaunchHost,
    string? ModuleDirectoryOverride,
    string? InstallDirectoryOverride,
    string? MetadataVersionTag = null);
