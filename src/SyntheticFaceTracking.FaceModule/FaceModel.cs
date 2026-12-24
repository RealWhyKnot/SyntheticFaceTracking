using System.Buffers.Binary;
using System.Text.Json;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceModel
{
    private const int Version = 2;
    private const int MaxHeaderBytes = 1 << 20;
    private const long MaxModelBytes = 64L * 1024 * 1024;
    private const int MaxHidden = 2048;
    private const int MaxLayers = 8;
    private const int MaxKernel = 16;
    private const int MaxOutputs = 256;
    private const int MaxModelNameLength = 128;
    private const int MaxDelayMs = 1000;

    private FaceModel(ModelHeader header, int inputChannels, WeightReader weights)
    {
        Header = header;
        Mapper = new ExpressionMapper(header.Channels);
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

    public ExpressionMapper Mapper { get; }

    public int InputChannels { get; }

    public float[] Mean { get; }

    public float[] Scale { get; }

    public Matrix Encode { get; }

    public float[] EncodeBias { get; }

    public IReadOnlyList<GruWeights> Layers { get; }

    public Matrix Decode { get; }

    public float[] DecodeBias { get; }

    public static FaceModel Load(Stream stream)
    {
        byte[] prefix = new byte[12];
        stream.ReadExactly(prefix);
        int headerBytes = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(8));
        if (!prefix.AsSpan(0, 4).SequenceEqual("SFTM"u8)
            || BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(4)) != Version
            || headerBytes is <= 0 or > MaxHeaderBytes)
        {
            throw new InvalidDataException("not a Synthetic Face Tracking model this version can read");
        }

        byte[] json = new byte[headerBytes];
        stream.ReadExactly(json);
        ModelHeader header = ParseHeader(json);
        int inputChannels = MelFeatures.Bands * (1 + (header.CmnAlpha > 0.0f ? 1 : 0) + (header.UseDelta ? 1 : 0));
        long expectedPayload = ComputePayloadBytes(header, inputChannels);
        if (expectedPayload is <= 0 or > MaxModelBytes)
        {
            throw new InvalidDataException("the model exceeds the maximum supported size");
        }

        if (stream.CanSeek)
        {
            long remaining = stream.Length - stream.Position;
            if (remaining != expectedPayload)
            {
                throw new InvalidDataException("the model file size does not match its header");
            }
        }

        return new FaceModel(header, inputChannels, new WeightReader(stream));
    }

    private static long ComputePayloadBytes(ModelHeader header, int inputChannels)
    {
        long hidden = header.Hidden;
        long layers = header.Layers;
        long outputs = header.Outputs;
        long kernel = header.ConvKernel;
        long weightBytes = header.WeightBytes;
        long gates = hidden * 3L;

        long statsBytes = 2L * MelFeatures.Bands * sizeof(float);
        long encodeBytes = (hidden * kernel * inputChannels * weightBytes) + (hidden * sizeof(float));
        long gruLayerBytes = (2L * gates * hidden * weightBytes) + (2L * gates * sizeof(float));
        long decodeBytes = (outputs * hidden * weightBytes) + (outputs * sizeof(float));
        return statsBytes + encodeBytes + (layers * gruLayerBytes) + decodeBytes;
    }

    private static ModelHeader ParseHeader(byte[] json)
    {
        ModelHeader? header;
        try
        {
            header = JsonSerializer.Deserialize(json, ModelJsonContext.Default.ModelHeader);
        }
        catch (JsonException ex)
        {
            throw new InvalidDataException("the model header is damaged", ex);
        }

        bool sensible = header is
        {
            Hidden: > 0 and <= MaxHidden,
            Layers: > 0 and <= MaxLayers,
            ConvKernel: >= 2 and <= MaxKernel,
            CmnAlpha: >= 0.0f and <= 1.0f,
            WeightBytes: 2 or 4,
            DelayMs: >= 0 and <= MaxDelayMs,
            Name: not null,
            Supported: not null,
            Channels: not null,
        }
            && float.IsFinite(header.CmnAlpha)
            && !string.IsNullOrWhiteSpace(header.Name)
            && header.Name.Length <= MaxModelNameLength
            && header.Name.All(character => !char.IsControl(character))
            && header.Outputs is > 0 and <= MaxOutputs
            && header.Outputs == header.Channels.Count
            && header.Outputs == header.Supported.Count
            && header.Channels.All(name => !string.IsNullOrEmpty(name));
        return sensible ? header! : throw new InvalidDataException("the model header does not describe a usable network");
    }
}
