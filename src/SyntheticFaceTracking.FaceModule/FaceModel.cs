using System.Buffers.Binary;
using System.Text.Json;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceModel
{
    private const int SingleVersion = 2;
    private const int EnsembleVersion = 3;
    private const int MaxEnsembleMembers = 4;
    private const int MaxHeaderBytes = 1 << 20;
    private const long MaxModelBytes = 64L * 1024 * 1024;
    private const int MaxHidden = 2048;
    private const int MaxLayers = 8;
    private const int MaxKernel = 16;
    private const int MaxOutputs = 256;
    private const int MaxModelNameLength = 128;
    private const int MaxDelayMs = 1000;

    private FaceModel(FaceModelMember[] members)
    {
        Members = members;
        Header = members[0].Header;
        Mapper = new ExpressionMapper(Header.Channels);
    }

    public ModelHeader Header { get; }

    public ExpressionMapper Mapper { get; }

    public IReadOnlyList<FaceModelMember> Members { get; }

    public static FaceModel Load(Stream stream) => new(LoadMembers(stream));

    internal static FaceModelMember[] LoadMembers(Stream stream)
    {
        byte[] prefix = new byte[12];
        stream.ReadExactly(prefix);
        if (!prefix.AsSpan(0, 4).SequenceEqual("SFTM"u8))
        {
            throw new InvalidDataException("not a Synthetic Face Tracking model this version can read");
        }

        int version = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(4));
        int third = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(8));
        return version switch
        {
            SingleVersion => [LoadMemberBody(stream, third)],
            EnsembleVersion => LoadEnsembleMembers(stream, third),
            _ => throw new InvalidDataException("not a Synthetic Face Tracking model this version can read"),
        };
    }

    private static FaceModelMember[] LoadEnsembleMembers(Stream stream, int memberCount)
    {
        if (memberCount is < 1 or > MaxEnsembleMembers)
        {
            throw new InvalidDataException("not a Synthetic Face Tracking model this version can read");
        }

        var members = new FaceModelMember[memberCount];
        long totalBytes = 12L;
        byte[] lengthBuffer = new byte[4];
        for (int index = 0; index < memberCount; index++)
        {
            stream.ReadExactly(lengthBuffer);
            int memberBytes = BinaryPrimitives.ReadInt32LittleEndian(lengthBuffer);
            if (memberBytes <= 12 || memberBytes > MaxModelBytes || totalBytes + 4L + memberBytes > MaxModelBytes)
            {
                throw new InvalidDataException("the model exceeds the maximum supported size");
            }

            if (stream.CanSeek && stream.Length - stream.Position < memberBytes)
            {
                throw new InvalidDataException("the model file size does not match its header");
            }

            totalBytes += 4L + memberBytes;
            byte[] slice = new byte[memberBytes];
            stream.ReadExactly(slice);
            using var memberStream = new MemoryStream(slice, writable: false);
            FaceModelMember member = LoadSingleMember(memberStream);
            if (index > 0 && !HeadersCompatible(members[0].Header, member.Header))
            {
                throw new InvalidDataException("ensemble members do not share the same output layout");
            }

            members[index] = member;
        }

        return stream.ReadByte() < 0
            ? members
            : throw new InvalidDataException("the model file is longer than its header says");
    }

    private static FaceModelMember LoadSingleMember(Stream stream)
    {
        byte[] prefix = new byte[12];
        stream.ReadExactly(prefix);
        if (!prefix.AsSpan(0, 4).SequenceEqual("SFTM"u8)
            || BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(4)) != SingleVersion)
        {
            throw new InvalidDataException("not a Synthetic Face Tracking model this version can read");
        }

        int headerBytes = BinaryPrimitives.ReadInt32LittleEndian(prefix.AsSpan(8));
        return LoadMemberBody(stream, headerBytes);
    }

    private static FaceModelMember LoadMemberBody(Stream stream, int headerBytes)
    {
        if (headerBytes is <= 0 or > MaxHeaderBytes)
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

        return new FaceModelMember(header, inputChannels, new WeightReader(stream));
    }

    private static bool HeadersCompatible(ModelHeader first, ModelHeader candidate) =>
        first.Outputs == candidate.Outputs
        && first.DelayMs == candidate.DelayMs
        && first.Channels.SequenceEqual(candidate.Channels, StringComparer.Ordinal)
        && first.Supported.SequenceEqual(candidate.Supported);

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
