using System.Text.Json.Serialization;

namespace SyntheticFaceTracking.Recorder;

internal sealed record SessionSummary
{
    public const int CurrentSchemaVersion = 2;

    public int SchemaVersion { get; init; } = CurrentSchemaVersion;

    public required string Status { get; init; }

    [JsonIgnore]
    public string Directory { get; init; } = string.Empty;

    public required DateTimeOffset StartUtc { get; init; }

    public required DateTimeOffset EndUtc { get; init; }

    public required double DurationS { get; init; }

    public required long FrameCount { get; init; }

    public required long ValidFaceFrames { get; init; }

    public required long ValidEyeFrames { get; init; }

    public required long AudioSamples { get; init; }

    public int AudioSampleRate { get; init; } = AudioFormat.SampleRate;

    public required double SpeechActiveRatio { get; init; }

    public required double RmsDbfsMean { get; init; }

    public required string MicDevice { get; init; }

    public string? AudioError { get; init; }

    public string? AudioDisconnectReason { get; init; }

    public required int AudioGapCount { get; init; }

    public required double AudioGapMsTotal { get; init; }

    public required int FaceStateBytes { get; init; }

    public required long StopwatchFrequency { get; init; }

    public required long SessionStartTicks { get; init; }

    public required long AudioStartTicks { get; init; }

    public required long AudioEndTicks { get; init; }

    public required long LastChangeTicks { get; init; }

    public string? DiscardReason { get; init; }
}
