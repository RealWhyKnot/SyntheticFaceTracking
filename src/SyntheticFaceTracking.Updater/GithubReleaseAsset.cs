using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.Updater;

internal sealed record GithubReleaseAsset(
    [property: JsonPropertyName("name")] string Name,
    [property: JsonPropertyName("browser_download_url")] string? BrowserDownloadUrl,
    [property: JsonPropertyName("size")] long Size);
