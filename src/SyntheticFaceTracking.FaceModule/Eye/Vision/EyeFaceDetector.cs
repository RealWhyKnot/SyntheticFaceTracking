using System.Runtime.CompilerServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class EyeFaceDetector
{
    public const int MaxFaces = FaceAnchorDetector.MaxFaces;
    private const int GridCount = FrameGeometry.EyeGridWidth * FrameGeometry.EyeGridHeight;

    private readonly EyeFaceModel _model;
    private readonly float[] _bufA;
    private readonly float[] _bufB;
    private readonly float[] _bufTmp;
    private readonly float[] _skip;
    private readonly float[] _rawOut = new float[GridCount * EyeFaceModel.HeadChannels];
    private readonly float[] _probGrid = new float[GridCount];

    public EyeFaceDetector(EyeFaceModel model)
    {
        ArgumentNullException.ThrowIfNull(model);
        _model = model;
        _bufA = new float[model.MaxActivationFloats];
        _bufB = new float[model.MaxActivationFloats];
        _bufTmp = new float[model.MaxActivationFloats];
        _skip = new float[model.SkipFloats];
    }

    public float ScoreThreshold => _model.Header.ScoreThreshold;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public int Detect(ReadOnlySpan<float> rgbHwc, Span<FaceAnchor> output)
    {
        if (output.IsEmpty)
        {
            return 0;
        }

        EvaluateRaw(rgbHwc, _rawOut);
        return DecodeDetections(_rawOut, _model.Header.ScoreThreshold, output);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    internal void EvaluateRaw(ReadOnlySpan<float> rgbHwc, Span<float> rawOutput)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(rgbHwc.Length, FrameGeometry.RgbFloatCount, nameof(rgbHwc));
        ArgumentOutOfRangeException.ThrowIfLessThan(rawOutput.Length, GridCount * EyeFaceModel.HeadChannels, nameof(rawOutput));

        float[] bufA = _bufA;
        for (int idx = 0; idx < rgbHwc.Length; idx++)
        {
            float sample = rgbHwc[idx];
            bufA[idx] = sample is >= -4.0f and <= 4.0f
                ? sample
                : float.IsFinite(sample) ? Math.Clamp(sample, -4.0f, 4.0f) : 0.0f;
        }

        float[] src = bufA;
        float[] dst = _bufB;
        int curH = FrameGeometry.Height;
        int curW = FrameGeometry.Width;

        EyeFaceLayer[] layers = _model.Layers;
        for (int index = 0; index < layers.Length; index++)
        {
            EyeFaceLayer layer = layers[index];
            if (ExecuteLayer(layer, ref src, ref dst, ref curH, ref curW, rawOutput))
            {
                return;
            }

            if (layer.SaveSkip)
            {
                src.AsSpan(0, curH * curW * layer.OutChannels).CopyTo(_skip);
            }
        }
    }

    private bool ExecuteLayer(
        EyeFaceLayer layer,
        ref float[] src,
        ref float[] dst,
        ref int curH,
        ref int curW,
        Span<float> rawOutput)
    {
        switch (layer.Op)
        {
            case EyeFaceLayerOp.Conv3x3:
                {
                    int outH = (curH + layer.Stride - 1) / layer.Stride;
                    int outW = (curW + layer.Stride - 1) / layer.Stride;
                    EyeFaceKernels.RunConv3x3(src, curH, curW, layer.InChannels, dst, outH, outW, layer.OutChannels, layer.Stride, layer.Dilation, layer.WeightA, layer.BiasA, layer.HardSwish);
                    curH = outH;
                    curW = outW;
                    (src, dst) = (dst, src);
                    return false;
                }

            case EyeFaceLayerOp.DepthwiseSeparable:
                {
                    int outH = (curH + layer.Stride - 1) / layer.Stride;
                    int outW = (curW + layer.Stride - 1) / layer.Stride;
                    EyeFaceKernels.RunDepthwise3x3(src, curH, curW, layer.InChannels, _bufTmp, outH, outW, layer.Stride, layer.Dilation, layer.WeightA, layer.BiasA);
                    float[]? residualSrc = layer.Residual ? src : null;
                    EyeFaceKernels.RunPointwise1x1(_bufTmp, outH * outW, layer.InChannels, dst, layer.OutChannels, layer.WeightB!, layer.BiasB!, residualSrc, layer.HardSwish);
                    curH = outH;
                    curW = outW;
                    (src, dst) = (dst, src);
                    return false;
                }

            case EyeFaceLayerOp.FpnUp:
                {
                    EyeFaceKernels.RunPointwise1x1(src, curH * curW, layer.InChannels, _bufTmp, layer.OutChannels, layer.WeightA, layer.BiasA, residual: null, hardSwish: false);
                    EyeFaceKernels.RunUpsampleAddActivate(_bufTmp, curH, curW, layer.OutChannels, _skip, dst, layer.HardSwish);
                    curH *= 2;
                    curW *= 2;
                    (src, dst) = (dst, src);
                    return false;
                }

            case EyeFaceLayerOp.Head:
                {
                    EyeFaceKernels.RunPointwise1x1(src, curH * curW, layer.InChannels, dst, layer.OutChannels, layer.WeightA, layer.BiasA, residual: null, hardSwish: false);
                    dst.AsSpan(0, GridCount * EyeFaceModel.HeadChannels).CopyTo(rawOutput);
                    return true;
                }

            default:
                throw new InvalidOperationException($"unsupported SFED op {layer.Op}");
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private int DecodeDetections(ReadOnlySpan<float> raw, float threshold, Span<FaceAnchor> output)
    {
        for (int cell = 0; cell < GridCount; cell++)
        {
            float logit = raw[cell * EyeFaceModel.HeadChannels];
            _probGrid[cell] = float.IsFinite(logit) ? 1.0f / (1.0f + MathF.Exp(-logit)) : 0.0f;
        }

        int maxOut = Math.Min(output.Length, MaxFaces);
        int count = 0;
        Span<float> widths = stackalloc float[MaxFaces];
        Span<float> heights = stackalloc float[MaxFaces];

        for (int gy = 0; gy < FrameGeometry.EyeGridHeight; gy++)
        {
            int rowBase = gy * FrameGeometry.EyeGridWidth;
            for (int gx = 0; gx < FrameGeometry.EyeGridWidth; gx++)
            {
                float score = _probGrid[rowBase + gx];
                if (!float.IsFinite(score) || score < threshold || !IsLocalMax3x3(gx, gy, score))
                {
                    continue;
                }

                int off = (rowBase + gx) * EyeFaceModel.HeadChannels;
                float rawDx = raw[off + 1];
                float rawDy = raw[off + 2];
                float rawW = raw[off + 3];
                float rawH = raw[off + 4];
                if (!float.IsFinite(rawDx) || !float.IsFinite(rawDy) || !float.IsFinite(rawW) || !float.IsFinite(rawH))
                {
                    continue;
                }

                float dx = 1.0f / (1.0f + MathF.Exp(-rawDx));
                float dy = 1.0f / (1.0f + MathF.Exp(-rawDy));
                float bw = MathF.Exp(Math.Clamp(rawW, -4.0f, 1.0f));
                float bh = MathF.Exp(Math.Clamp(rawH, -4.0f, 1.0f));

                float px = (gx + dx) * FrameGeometry.EyeGridStride;
                float py = (gy + dy) * FrameGeometry.EyeGridStride;
                float normX = Math.Clamp((px / FrameGeometry.Width * 2.0f) - 1.0f, -1.0f, 1.0f);
                float normY = Math.Clamp(1.0f - (py / FrameGeometry.Height * 2.0f), -1.0f, 1.0f);
                float eyeHalfSpan = Math.Clamp(bw * 0.42f, 0.025f, 0.35f);
                var candidate = new FaceAnchor(normX, normY, eyeHalfSpan, score, IsBrightEyes: false);

                InsertWithNms(output, widths, heights, ref count, maxOut, candidate, bw, bh);
            }
        }

        return count;
    }

    private bool IsLocalMax3x3(int gx, int gy, float centerScore)
    {
        int y0 = Math.Max(0, gy - 1);
        int y1 = Math.Min(FrameGeometry.EyeGridHeight - 1, gy + 1);
        int x0 = Math.Max(0, gx - 1);
        int x1 = Math.Min(FrameGeometry.EyeGridWidth - 1, gx + 1);
        for (int ny = y0; ny <= y1; ny++)
        {
            int rowBase = ny * FrameGeometry.EyeGridWidth;
            for (int nx = x0; nx <= x1; nx++)
            {
                if (_probGrid[rowBase + nx] > centerScore)
                {
                    return false;
                }
            }
        }

        return true;
    }

    private static void InsertWithNms(
        Span<FaceAnchor> output,
        Span<float> widths,
        Span<float> heights,
        ref int count,
        int maxOut,
        FaceAnchor candidate,
        float bw,
        float bh)
    {
        for (int existing = 0; existing < count; existing++)
        {
            float minDx = Math.Max(0.06f, (widths[existing] + bw) * 0.55f);
            float minDy = Math.Max(0.08f, (heights[existing] + bh) * 0.55f);
            if (MathF.Abs(output[existing].CenterX - candidate.CenterX) < minDx
                && MathF.Abs(output[existing].CenterY - candidate.CenterY) < minDy)
            {
                if (candidate.Confidence > output[existing].Confidence)
                {
                    output[existing] = candidate;
                    widths[existing] = bw;
                    heights[existing] = bh;
                    BubbleUp(output, widths, heights, existing);
                }

                return;
            }
        }

        int insertAt = count;
        while (insertAt > 0 && output[insertAt - 1].Confidence < candidate.Confidence)
        {
            if (insertAt < maxOut)
            {
                output[insertAt] = output[insertAt - 1];
                widths[insertAt] = widths[insertAt - 1];
                heights[insertAt] = heights[insertAt - 1];
            }

            insertAt--;
        }

        if (insertAt < maxOut)
        {
            output[insertAt] = candidate;
            widths[insertAt] = bw;
            heights[insertAt] = bh;
            if (count < maxOut)
            {
                count++;
            }
        }
    }

    private static void BubbleUp(Span<FaceAnchor> output, Span<float> widths, Span<float> heights, int index)
    {
        while (index > 0 && output[index - 1].Confidence < output[index].Confidence)
        {
            (output[index - 1], output[index]) = (output[index], output[index - 1]);
            (widths[index - 1], widths[index]) = (widths[index], widths[index - 1]);
            (heights[index - 1], heights[index]) = (heights[index], heights[index - 1]);
            index--;
        }
    }
}
