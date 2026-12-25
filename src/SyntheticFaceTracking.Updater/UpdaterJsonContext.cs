using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.Updater;

[JsonSourceGenerationOptions(
    PropertyNameCaseInsensitive = true,
    ReadCommentHandling = System.Text.Json.JsonCommentHandling.Skip,
    AllowTrailingCommas = true,
    WriteIndented = true)]
[JsonSerializable(typeof(List<GithubRelease>))]
[JsonSerializable(typeof(InstallMetadata))]
[JsonSerializable(typeof(ModuleManifest))]
internal sealed partial class UpdaterJsonContext : JsonSerializerContext;
