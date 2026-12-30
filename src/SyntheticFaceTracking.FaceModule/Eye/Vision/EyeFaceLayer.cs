namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class EyeFaceLayer
{
    public EyeFaceLayer(
        EyeFaceLayerOp op,
        int inChannels,
        int outChannels,
        int stride,
        int dilation,
        bool residual,
        bool saveSkip,
        bool hardSwish,
        float[] weightA,
        float[] biasA,
        float[]? weightB = null,
        float[]? biasB = null)
    {
        Op = op;
        InChannels = inChannels;
        OutChannels = outChannels;
        Stride = stride;
        Dilation = dilation;
        Residual = residual;
        SaveSkip = saveSkip;
        HardSwish = hardSwish;
        WeightA = weightA;
        BiasA = biasA;
        WeightB = weightB;
        BiasB = biasB;
    }

    public EyeFaceLayerOp Op { get; }

    public int InChannels { get; }

    public int OutChannels { get; }

    public int Stride { get; }

    public int Dilation { get; }

    public bool Residual { get; }

    public bool SaveSkip { get; }

    public bool HardSwish { get; }

    public float[] WeightA { get; }

    public float[] BiasA { get; }

    public float[]? WeightB { get; }

    public float[]? BiasB { get; }
}
