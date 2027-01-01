using System.Text.Json.Serialization;
using SyntheticFaceTracking.FaceModule.Eye;
using SyntheticFaceTracking.FaceModule.Eye.Vision;

namespace SyntheticFaceTracking.FaceModule;

[JsonSourceGenerationOptions(PropertyNamingPolicy = JsonKnownNamingPolicy.SnakeCaseLower, PropertyNameCaseInsensitive = true)]
[JsonSerializable(typeof(ModelHeader))]
[JsonSerializable(typeof(ModuleSettings))]
[JsonSerializable(typeof(EyeFaceHeader))]
[JsonSerializable(typeof(VrViewPromptState))]
internal sealed partial class ModelJsonContext : JsonSerializerContext;
