using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.Updater;

internal sealed record InstallMetadata(
    [property: JsonPropertyName("version")] string? Version,
    [property: JsonPropertyName("channel")] string? Channel,
    [property: JsonPropertyName("module_id")] string? ModuleId,
    [property: JsonPropertyName("module_dir")] string? ModuleDir,
    [property: JsonPropertyName("install_dir")] string? InstallDir);
