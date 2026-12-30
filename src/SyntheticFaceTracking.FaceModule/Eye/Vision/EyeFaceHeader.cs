using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class EyeFaceHeader
{
    [JsonPropertyName("name")]
    public string Name { get; set; } = string.Empty;

    [JsonPropertyName("inputWidth")]
    public int InputWidth { get; set; }

    [JsonPropertyName("inputHeight")]
    public int InputHeight { get; set; }

    [JsonPropertyName("gridWidth")]
    public int GridWidth { get; set; }

    [JsonPropertyName("gridHeight")]
    public int GridHeight { get; set; }

    [JsonPropertyName("scoreThreshold")]
    public float ScoreThreshold { get; set; } = 0.45f;

    [JsonPropertyName("animeRecall")]
    public float AnimeRecall { get; set; }

    [JsonPropertyName("animePrecision")]
    public float AnimePrecision { get; set; }

    [JsonPropertyName("emptyRoomFpRate")]
    public float EmptyRoomFpRate { get; set; }

    [JsonPropertyName("layers")]
    public EyeFaceLayerSpec[] Layers { get; set; } = [];
}
