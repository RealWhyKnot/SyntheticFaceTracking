namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceModelMember
{
    public FaceModelMember(ModelHeader header, int inputChannels, WeightReader weights)
    {
        Header = header;
        InputChannels = inputChannels;
        Mean = weights.Read(MelFeatures.Bands);
        Scale = weights.Read(MelFeatures.Bands);
        Encode = weights.ReadMatrix(header.Hidden, header.ConvKernel * InputChannels, header.WeightBytes);
        EncodeBias = weights.Read(header.Hidden);
        var layers = new GruWeights[header.Layers];
        for (int layer = 0; layer < layers.Length; layer++)
        {
            layers[layer] = new GruWeights(
                weights.ReadMatrix(header.Hidden * 3, header.Hidden, header.WeightBytes),
                weights.ReadMatrix(header.Hidden * 3, header.Hidden, header.WeightBytes),
                weights.Read(header.Hidden * 3),
                weights.Read(header.Hidden * 3));
        }

        Layers = layers;
        Decode = weights.ReadMatrix(header.Outputs, header.Hidden, header.WeightBytes);
        DecodeBias = weights.Read(header.Outputs);
        weights.ExpectEnd();
    }

    public ModelHeader Header { get; }

    public int InputChannels { get; }

    public float[] Mean { get; }

    public float[] Scale { get; }

    public Matrix Encode { get; }

    public float[] EncodeBias { get; }

    public IReadOnlyList<GruWeights> Layers { get; }

    public Matrix Decode { get; }

    public float[] DecodeBias { get; }
}
