using System.Buffers.Binary;
using System.Reflection;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class EyeFaceModel
{
    public const string EmbeddedResourceName = "eye_face.sfed";
    public const int HeadChannels = 5;

    private const int FormatVersion = 1;
    private const int MaxHeaderBytes = 1 << 20;
    private const int MaxModelBytes = 8 << 20;
    private const int MaxChannels = 256;
    private const int MaxLayers = 64;

    private EyeFaceModel(EyeFaceHeader header, EyeFaceLayer[] layers, int maxActivationFloats, int skipFloats)
    {
        Header = header;
        Layers = layers;
        MaxActivationFloats = maxActivationFloats;
        SkipFloats = skipFloats;
    }

    public EyeFaceHeader Header { get; }

    public EyeFaceLayer[] Layers { get; }

    public int MaxActivationFloats { get; }

    public int SkipFloats { get; }

    public static EyeFaceModel? TryLoadEmbedded()
    {
        using Stream? stream = Assembly.GetExecutingAssembly().GetManifestResourceStream(EmbeddedResourceName);
        if (stream is null)
        {
            return null;
        }

        try
        {
            return Load(stream);
        }
        catch (Exception ex) when (ex is InvalidDataException or IOException or JsonException or NotSupportedException)
        {
            return null;
        }
    }

    public static EyeFaceModel Load(Stream stream)
    {
        ArgumentNullException.ThrowIfNull(stream);
        if (stream.CanSeek && stream.Length > MaxModelBytes)
        {
            throw new InvalidDataException("eye face model exceeds maximum allowed size");
        }

        (EyeFaceHeader header, int totalBytesRead) = ReadHeader(stream);
        var state = new LoadShapeState(header.InputHeight, header.InputWidth, 3);
        var layers = new EyeFaceLayer[header.Layers.Length];

        for (int index = 0; index < header.Layers.Length; index++)
        {
            layers[index] = LoadLayer(stream, header, header.Layers[index], ref state, ref totalBytesRead);
        }

        return layers[^1].Op == EyeFaceLayerOp.Head
            ? new EyeFaceModel(header, layers, state.MaxAct, Math.Max(1, state.MaxSkip))
            : throw new InvalidDataException("SFED model must end with a head layer");
    }

    private static (EyeFaceHeader Header, int BytesRead) ReadHeader(Stream stream)
    {
        Span<byte> prefix = stackalloc byte[12];
        stream.ReadExactly(prefix);
        if (prefix[0] != 'S' || prefix[1] != 'F' || prefix[2] != 'E' || prefix[3] != 'D')
        {
            throw new InvalidDataException("invalid SFED magic bytes");
        }

        int version = BinaryPrimitives.ReadInt32LittleEndian(prefix[4..8]);
        if (version != FormatVersion)
        {
            throw new InvalidDataException($"unsupported SFED version {version}");
        }

        int headerSize = BinaryPrimitives.ReadInt32LittleEndian(prefix[8..12]);
        if (headerSize is <= 0 or > MaxHeaderBytes)
        {
            throw new InvalidDataException($"invalid SFED header size {headerSize}");
        }

        byte[] headerBytes = new byte[headerSize];
        stream.ReadExactly(headerBytes);
        EyeFaceHeader header = JsonSerializer.Deserialize(headerBytes, ModelJsonContext.Default.EyeFaceHeader)
            ?? throw new InvalidDataException("SFED header JSON was empty");
        ValidateHeader(header);
        return (header, 12 + headerSize);
    }

    private static EyeFaceLayer LoadLayer(
        Stream stream,
        EyeFaceHeader header,
        EyeFaceLayerSpec? spec,
        ref LoadShapeState state,
        ref int totalBytesRead)
    {
        if (spec is null)
        {
            throw new InvalidDataException("SFED layer entry was null");
        }

        ValidateSpec(spec, state.Channels);
        bool hswish = string.Equals(spec.Act, "hswish", StringComparison.Ordinal);
        EyeFaceLayerOp op = ParseOp(spec.Op);

        EyeFaceLayer layer = op switch
        {
            EyeFaceLayerOp.Conv3x3 => LoadConvLayer(stream, spec, hswish, ref state, ref totalBytesRead),
            EyeFaceLayerOp.DepthwiseSeparable => LoadDepthwiseLayer(stream, spec, hswish, ref state, ref totalBytesRead),
            EyeFaceLayerOp.FpnUp => LoadFpnLayer(stream, spec, hswish, ref state, ref totalBytesRead),
            EyeFaceLayerOp.Head => LoadHeadLayer(stream, header, spec, ref state, ref totalBytesRead),
            _ => throw new InvalidDataException($"unsupported SFED layer op {spec.Op}"),
        };

        state.MaxAct = Math.Max(state.MaxAct, state.Height * state.Width * state.Channels);
        if (layer.SaveSkip)
        {
            state.SkipHeight = state.Height;
            state.SkipWidth = state.Width;
            state.SkipChannels = state.Channels;
            state.MaxSkip = Math.Max(state.MaxSkip, state.Height * state.Width * state.Channels);
        }

        return layer;
    }

    private static EyeFaceLayer LoadConvLayer(
        Stream stream,
        EyeFaceLayerSpec spec,
        bool hswish,
        ref LoadShapeState state,
        ref int totalBytesRead)
    {
        float[] weights = ReadHalfArray(stream, 9 * spec.InChannels * spec.OutChannels, ref totalBytesRead);
        float[] bias = ReadHalfArray(stream, spec.OutChannels, ref totalBytesRead);
        state.Height = (state.Height + spec.Stride - 1) / spec.Stride;
        state.Width = (state.Width + spec.Stride - 1) / spec.Stride;
        state.Channels = spec.OutChannels;
        return new EyeFaceLayer(EyeFaceLayerOp.Conv3x3, spec.InChannels, spec.OutChannels, spec.Stride, spec.Dilation, residual: false, spec.SaveSkip, hswish, weights, bias);
    }

    private static EyeFaceLayer LoadDepthwiseLayer(
        Stream stream,
        EyeFaceLayerSpec spec,
        bool hswish,
        ref LoadShapeState state,
        ref int totalBytesRead)
    {
        if (spec.Residual && (spec.Stride != 1 || spec.InChannels != spec.OutChannels))
        {
            throw new InvalidDataException("residual dsconv requires stride=1 and matching channels");
        }

        float[] dwW = ReadHalfArray(stream, 9 * spec.InChannels, ref totalBytesRead);
        float[] dwB = ReadHalfArray(stream, spec.InChannels, ref totalBytesRead);
        float[] pwW = ReadHalfArray(stream, spec.InChannels * spec.OutChannels, ref totalBytesRead);
        float[] pwB = ReadHalfArray(stream, spec.OutChannels, ref totalBytesRead);
        state.Height = (state.Height + spec.Stride - 1) / spec.Stride;
        state.Width = (state.Width + spec.Stride - 1) / spec.Stride;
        state.MaxAct = Math.Max(state.MaxAct, state.Height * state.Width * spec.InChannels);
        state.Channels = spec.OutChannels;
        return new EyeFaceLayer(EyeFaceLayerOp.DepthwiseSeparable, spec.InChannels, spec.OutChannels, spec.Stride, spec.Dilation, spec.Residual, spec.SaveSkip, hswish, dwW, dwB, pwW, pwB);
    }

    private static EyeFaceLayer LoadFpnLayer(
        Stream stream,
        EyeFaceLayerSpec spec,
        bool hswish,
        ref LoadShapeState state,
        ref int totalBytesRead)
    {
        if (state.SkipChannels == 0 || state.Height * 2 != state.SkipHeight || state.Width * 2 != state.SkipWidth || spec.OutChannels != state.SkipChannels)
        {
            throw new InvalidDataException("fpn_up shape does not match saved skip tensor");
        }

        float[] pwW = ReadHalfArray(stream, spec.InChannels * spec.OutChannels, ref totalBytesRead);
        float[] pwB = ReadHalfArray(stream, spec.OutChannels, ref totalBytesRead);
        state.Height = state.SkipHeight;
        state.Width = state.SkipWidth;
        state.Channels = spec.OutChannels;
        return new EyeFaceLayer(EyeFaceLayerOp.FpnUp, spec.InChannels, spec.OutChannels, stride: 1, dilation: 1, residual: false, saveSkip: false, hswish, pwW, pwB);
    }

    private static EyeFaceLayer LoadHeadLayer(
        Stream stream,
        EyeFaceHeader header,
        EyeFaceLayerSpec spec,
        ref LoadShapeState state,
        ref int totalBytesRead)
    {
        if (spec.OutChannels != HeadChannels || state.Height != header.GridHeight || state.Width != header.GridWidth)
        {
            throw new InvalidDataException("head layer dimensions do not match SFED grid");
        }

        float[] pwW = ReadHalfArray(stream, spec.InChannels * spec.OutChannels, ref totalBytesRead);
        float[] pwB = ReadHalfArray(stream, spec.OutChannels, ref totalBytesRead);
        state.Channels = spec.OutChannels;
        return new EyeFaceLayer(EyeFaceLayerOp.Head, spec.InChannels, spec.OutChannels, stride: 1, dilation: 1, residual: false, saveSkip: false, hardSwish: false, pwW, pwB);
    }

    private static void ValidateHeader(EyeFaceHeader header)
    {
        if (header.InputWidth != FrameGeometry.Width || header.InputHeight != FrameGeometry.Height)
        {
            throw new InvalidDataException($"SFED input dimensions {header.InputWidth}x{header.InputHeight} do not match {FrameGeometry.Width}x{FrameGeometry.Height}");
        }

        if (header.GridWidth != FrameGeometry.EyeGridWidth || header.GridHeight != FrameGeometry.EyeGridHeight)
        {
            throw new InvalidDataException($"SFED grid dimensions {header.GridWidth}x{header.GridHeight} do not match {FrameGeometry.EyeGridWidth}x{FrameGeometry.EyeGridHeight}");
        }

        if (!float.IsFinite(header.ScoreThreshold) || header.ScoreThreshold is <= 0.05f or >= 0.98f)
        {
            throw new InvalidDataException($"invalid SFED score threshold {header.ScoreThreshold}");
        }

        if (header.Layers is null || header.Layers.Length is 0 or > MaxLayers)
        {
            throw new InvalidDataException($"invalid SFED layer count {header.Layers?.Length ?? 0}");
        }
    }

    private static void ValidateSpec(EyeFaceLayerSpec spec, int expectedIn)
    {
        if (spec.InChannels != expectedIn || spec.InChannels is <= 0 or > MaxChannels)
        {
            throw new InvalidDataException($"layer input channels {spec.InChannels} expected {expectedIn}");
        }

        if (spec.OutChannels is <= 0 or > MaxChannels)
        {
            throw new InvalidDataException($"invalid output channels {spec.OutChannels}");
        }

        if (spec.Stride is not (1 or 2) || spec.Dilation is not (1 or 2))
        {
            throw new InvalidDataException($"unsupported stride={spec.Stride} dilation={spec.Dilation}");
        }
    }

    private static EyeFaceLayerOp ParseOp(string op) => op switch
    {
        "conv" => EyeFaceLayerOp.Conv3x3,
        "dsconv" => EyeFaceLayerOp.DepthwiseSeparable,
        "fpn_up" => EyeFaceLayerOp.FpnUp,
        "head" => EyeFaceLayerOp.Head,
        _ => throw new InvalidDataException($"unknown SFED op '{op}'"),
    };

    private static float[] ReadHalfArray(Stream stream, int count, ref int totalBytesRead)
    {
        int byteCount = checked(count * 2);
        totalBytesRead = checked(totalBytesRead + byteCount);
        if (totalBytesRead > MaxModelBytes)
        {
            throw new InvalidDataException("SFED payload exceeds maximum size");
        }

        byte[] raw = new byte[byteCount];
        stream.ReadExactly(raw);
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            ushort bits = BinaryPrimitives.ReadUInt16LittleEndian(raw.AsSpan(index * 2, 2));
            float val = (float)BitConverter.UInt16BitsToHalf(bits);
            if (!float.IsFinite(val))
            {
                throw new InvalidDataException("SFED model contains non-finite weight");
            }

            values[index] = val;
        }

        return values;
    }

    [StructLayout(LayoutKind.Auto)]
    private struct LoadShapeState
    {
        public int Height;
        public int Width;
        public int Channels;
        public int MaxAct;
        public int MaxSkip;
        public int SkipHeight;
        public int SkipWidth;
        public int SkipChannels;

        public LoadShapeState(int height, int width, int channels)
        {
            Height = height;
            Width = width;
            Channels = channels;
            MaxAct = height * width * channels;
        }
    }
}
