namespace SyntheticFaceTracking.Updater;

internal static class ReleaseSelector
{
    public const string RepositorySlug = "RealWhyKnot/SyntheticFaceTracking";

    public static string SetupAssetName(string versionText) =>
        $"SyntheticFaceTracking-Setup-{versionText}.exe";

    public static string SetupIntegrityAssetName(string versionText) =>
        $"SyntheticFaceTracking-Setup-{versionText}.integrity.tsv";

    public static string ZipAssetName(string versionText) =>
        $"SyntheticFaceTracking-{versionText}.zip";

    public static string ZipIntegrityAssetName(string versionText) =>
        $"SyntheticFaceTracking-{versionText}.integrity.tsv";

    public static UpdatePlan? Select(
        IReadOnlyList<GithubRelease> releases,
        ReleaseVersion? installedVersion,
        ReleaseChannel targetChannel,
        bool preferSetup,
        bool allowSameOrOlder = false)
    {
        UpdatePlan? best = null;

        foreach (GithubRelease release in releases)
        {
            if (release.Draft || string.IsNullOrWhiteSpace(release.TagName))
            {
                continue;
            }

            if (!ReleaseVersion.TryParse(release.TagName, out ReleaseVersion version))
            {
                continue;
            }

            bool isPrerelease = release.Prerelease || version.IsBeta;
            if (targetChannel == ReleaseChannel.Stable && isPrerelease)
            {
                continue;
            }

            if (!allowSameOrOlder && installedVersion is ReleaseVersion current && version <= current)
            {
                continue;
            }

            if (best is not null && version <= best.Version)
            {
                continue;
            }

            UpdatePlan? plan = TryBuildPlan(release, version, targetChannel, preferSetup);
            if (plan is not null)
            {
                best = plan;
            }
        }

        return best;
    }

    public static bool IsTrustedDownloadUrl(string? url, out Uri? parsed)
    {
        parsed = null;
        if (string.IsNullOrWhiteSpace(url)
            || !Uri.TryCreate(url, UriKind.Absolute, out Uri? candidate)
            || !string.Equals(candidate.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)
            || !string.IsNullOrEmpty(candidate.UserInfo))
        {
            return false;
        }

        if (string.Equals(candidate.Host, "github.com", StringComparison.OrdinalIgnoreCase)
            || candidate.Host.EndsWith(".githubusercontent.com", StringComparison.OrdinalIgnoreCase))
        {
            parsed = candidate;
            return true;
        }

        return false;
    }

    public static bool IsTrustedReleasePageUrl(string? url, out Uri? parsed)
    {
        parsed = null;
        if (string.IsNullOrWhiteSpace(url)
            || !Uri.TryCreate(url, UriKind.Absolute, out Uri? candidate)
            || !string.Equals(candidate.Scheme, Uri.UriSchemeHttps, StringComparison.OrdinalIgnoreCase)
            || !string.IsNullOrEmpty(candidate.UserInfo)
            || !string.Equals(candidate.Host, "github.com", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        if (!candidate.AbsolutePath.StartsWith($"/{RepositorySlug}/", StringComparison.OrdinalIgnoreCase))
        {
            return false;
        }

        parsed = candidate;
        return true;
    }

    private static UpdatePlan? TryBuildPlan(
        GithubRelease release,
        ReleaseVersion version,
        ReleaseChannel targetChannel,
        bool preferSetup)
    {
        IReadOnlyList<GithubReleaseAsset>? assets = release.Assets;
        if (assets is null || assets.Count == 0)
        {
            return null;
        }

        string versionText = release.TagName.StartsWith('v') || release.TagName.StartsWith('V')
            ? release.TagName[1..]
            : release.TagName;
        Uri? pageUrl = IsTrustedReleasePageUrl(release.HtmlUrl, out Uri? trustedPage) ? trustedPage : null;

        return preferSetup
            && TryFindPair(
                assets,
                SetupAssetName(versionText),
                SetupIntegrityAssetName(versionText),
                out Uri? setupUrl,
                out Uri? setupIntegrityUrl)
            ? new UpdatePlan(
                version,
                release.TagName,
                targetChannel,
                UpdatePackageKind.Setup,
                SetupAssetName(versionText),
                setupUrl!,
                SetupIntegrityAssetName(versionText),
                setupIntegrityUrl!,
                pageUrl)
            : TryFindPair(
            assets,
            ZipAssetName(versionText),
            ZipIntegrityAssetName(versionText),
            out Uri? zipUrl,
            out Uri? zipIntegrityUrl)
            ? new UpdatePlan(
                version,
                release.TagName,
                targetChannel,
                UpdatePackageKind.Zip,
                ZipAssetName(versionText),
                zipUrl!,
                ZipIntegrityAssetName(versionText),
                zipIntegrityUrl!,
                pageUrl)
            : null;
    }

    private static bool TryFindPair(
        IReadOnlyList<GithubReleaseAsset> assets,
        string packageName,
        string integrityName,
        out Uri? packageUrl,
        out Uri? integrityUrl)
    {
        packageUrl = null;
        integrityUrl = null;
        foreach (GithubReleaseAsset asset in assets)
        {
            if (packageUrl is null
                && string.Equals(asset.Name, packageName, StringComparison.Ordinal)
                && IsTrustedDownloadUrl(asset.BrowserDownloadUrl, out Uri? foundPackage))
            {
                packageUrl = foundPackage;
            }
            else if (integrityUrl is null
                && string.Equals(asset.Name, integrityName, StringComparison.Ordinal)
                && IsTrustedDownloadUrl(asset.BrowserDownloadUrl, out Uri? foundIntegrity))
            {
                integrityUrl = foundIntegrity;
            }
        }

        return packageUrl is not null && integrityUrl is not null;
    }
}
