namespace SyntheticFaceTracking.FaceModule;

internal sealed record ModelHeader(
    int Hidden,
    int Layers,
    int Outputs,
    int ConvKernel,
    float CmnAlpha,
    bool UseDelta,
    int WeightBytes,
    string Name,
    int DelayMs,
    IReadOnlyList<bool> Supported,
    IReadOnlyList<string> Channels);
