using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.Updater;

internal sealed record ModuleManifest(
    [property: JsonPropertyName("ModuleId")] string? ModuleId,
    [property: JsonPropertyName("Version")] string? Version,
    [property: JsonPropertyName("DllFileName")] string? DllFileName,
    [property: JsonPropertyName("ModuleName")] string? ModuleName,
    [property: JsonPropertyName("IsLocal")] bool? IsLocal);
