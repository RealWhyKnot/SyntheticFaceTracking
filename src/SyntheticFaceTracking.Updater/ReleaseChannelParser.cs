namespace SyntheticFaceTracking.Updater;

internal static class ReleaseChannelParser
{
    public static bool TryParse(string? value, out ReleaseChannel channel)
    {
        if (string.Equals(value, "stable", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "release", StringComparison.OrdinalIgnoreCase))
        {
            channel = ReleaseChannel.Stable;
            return true;
        }

        if (string.Equals(value, "beta", StringComparison.OrdinalIgnoreCase)
            || string.Equals(value, "prerelease", StringComparison.OrdinalIgnoreCase))
        {
            channel = ReleaseChannel.Beta;
            return true;
        }

        channel = ReleaseChannel.Stable;
        return false;
    }

    public static string Format(ReleaseChannel channel) =>
        channel == ReleaseChannel.Beta ? "beta" : "stable";
}
