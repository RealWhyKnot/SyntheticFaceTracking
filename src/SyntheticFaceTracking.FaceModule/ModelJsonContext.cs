using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.FaceModule;

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower, PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(ModelHeader))]
[JsonSerializable(typeof(ModuleSettings))]
internal sealed partial class ModelJsonContext : JsonSerializerContext;
