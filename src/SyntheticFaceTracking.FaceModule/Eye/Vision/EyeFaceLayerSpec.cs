using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class EyeFaceLayerSpec
{
    [JsonPropertyName("op")]
    public string Op { get; set; } = string.Empty;

    [JsonPropertyName("in")]
    public int InChannels { get; set; }

    [JsonPropertyName("out")]
    public int OutChannels { get; set; }

    [JsonPropertyName("stride")]
    public int Stride { get; set; } = 1;

    [JsonPropertyName("dilation")]
    public int Dilation { get; set; } = 1;

    [JsonPropertyName("residual")]
    public bool Residual { get; set; }

    [JsonPropertyName("saveSkip")]
    public bool SaveSkip { get; set; }

    [JsonPropertyName("act")]
    public string Act { get; set; } = "hswish";
}
