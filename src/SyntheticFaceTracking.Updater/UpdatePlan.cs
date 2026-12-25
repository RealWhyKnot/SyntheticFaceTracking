namespace SyntheticFaceTracking.Updater;

internal sealed record UpdatePlan(
    ReleaseVersion Version,
    string TagName,
    ReleaseChannel TargetChannel,
    UpdatePackageKind PackageKind,
    string PackageAssetName,
    Uri PackageDownloadUrl,
    string IntegrityAssetName,
    Uri IntegrityDownloadUrl,
    Uri? ReleasePageUrl);
