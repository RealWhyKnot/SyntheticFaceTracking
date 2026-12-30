using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class StereoLayoutDetector
{
    private const float MinStereoAspect = 1.95f;
    private const float StereoCorrelationThreshold = 0.78f;
    private const float EarlyRejectThreshold = 0.50f;
    private const float MinVariance = 36.0f;
    private const int EnterConfirmFrames = 4;
    private const int ExitConfirmFrames = 6;
    private const int StableConfidenceStreak = 12;
    private const int ReprobeIntervalFrames = 20;

    private int _stereoStreak;
    private int _monoStreak;
    private int _lastWidth;
    private int _lastHeight;
    private int _skipCounter;

    public bool IsSideBySideStereo { get; private set; }

    public void Reset()
    {
        _stereoStreak = 0;
        _monoStreak = 0;
        _lastWidth = 0;
        _lastHeight = 0;
        _skipCounter = 0;
        IsSideBySideStereo = false;
    }

    public bool UpdateAndNormalize(ReadOnlySpan<byte> rawFrame, int sourceWidth, int sourceHeight, Span<byte> monoFrame)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(rawFrame.Length, FrameGeometry.PixelCount, nameof(rawFrame));
        ArgumentOutOfRangeException.ThrowIfNotEqual(monoFrame.Length, FrameGeometry.PixelCount, nameof(monoFrame));

        bool isStereo = EvaluateLayout(rawFrame, sourceWidth, sourceHeight);
        if (isStereo)
        {
            ExpandRightHalf(rawFrame, monoFrame);
        }
        else
        {
            rawFrame.CopyTo(monoFrame);
        }

        return isStereo;
    }

    public bool UpdateInPlace(Span<byte> frame, int sourceWidth, int sourceHeight)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(frame.Length, FrameGeometry.PixelCount, nameof(frame));

        bool isStereo = EvaluateLayout(frame, sourceWidth, sourceHeight);
        if (isStereo)
        {
            ExpandRightHalfInPlace(frame);
        }

        return isStereo;
    }

    private bool EvaluateLayout(ReadOnlySpan<byte> rawFrame, int sourceWidth, int sourceHeight)
    {
        if (sourceWidth != _lastWidth || sourceHeight != _lastHeight)
        {
            _lastWidth = sourceWidth;
            _lastHeight = sourceHeight;
            _skipCounter = 0;
            _stereoStreak = 0;
            _monoStreak = 0;
        }

        if (sourceHeight <= 0 || (float)sourceWidth / sourceHeight < MinStereoAspect)
        {
            _stereoStreak = 0;
            _monoStreak++;
            if (_monoStreak >= ExitConfirmFrames)
            {
                IsSideBySideStereo = false;
            }

            return IsSideBySideStereo;
        }

        bool stable = (!IsSideBySideStereo && _monoStreak >= StableConfidenceStreak)
            || (IsSideBySideStereo && _stereoStreak >= StableConfidenceStreak);
        if (stable && _skipCounter > 0)
        {
            _skipCounter--;
            return IsSideBySideStereo;
        }

        bool looksStereo = ComputeBestStereoCorrelation(rawFrame) >= StereoCorrelationThreshold;
        if (looksStereo)
        {
            _stereoStreak++;
            _monoStreak = 0;
            if (_stereoStreak >= EnterConfirmFrames)
            {
                IsSideBySideStereo = true;
            }
        }
        else
        {
            _monoStreak++;
            _stereoStreak = 0;
            if (_monoStreak >= ExitConfirmFrames)
            {
                IsSideBySideStereo = false;
            }
        }

        if ((!IsSideBySideStereo && _monoStreak >= StableConfidenceStreak)
            || (IsSideBySideStereo && _stereoStreak >= StableConfidenceStreak))
        {
            _skipCounter = ReprobeIntervalFrames;
        }

        return IsSideBySideStereo;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float ComputeBestStereoCorrelation(ReadOnlySpan<byte> frame)
    {
        float best = ComputeCorrelation(frame, 0);
        if (best >= StereoCorrelationThreshold)
        {
            return best;
        }

        best = Math.Max(best, ComputeCorrelation(frame, -2));
        best = Math.Max(best, ComputeCorrelation(frame, 2));
        if (best is < EarlyRejectThreshold or >= StereoCorrelationThreshold)
        {
            return best;
        }

        best = Math.Max(best, ComputeCorrelation(frame, -4));
        return Math.Max(best, ComputeCorrelation(frame, 4));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float ComputeCorrelation(ReadOnlySpan<byte> frame, int disparity)
    {
        const int Half = FrameGeometry.HalfWidth;
        const int XStart = 6;
        const int XEnd = Half - 6;
        const int YStart = 8;
        const int YEnd = FrameGeometry.Height - 8;

        long sumL = 0;
        long sumR = 0;
        long sumLL = 0;
        long sumRR = 0;
        long sumLR = 0;
        int count = 0;

        ref byte data = ref MemoryMarshal.GetReference(frame);
        for (int pixelY = YStart; pixelY < YEnd; pixelY += 2)
        {
            int row = pixelY * FrameGeometry.Width;
            for (int pixelX = XStart; pixelX < XEnd; pixelX += 2)
            {
                int rx = Half + pixelX + disparity;
                if (rx is < Half or >= FrameGeometry.Width)
                {
                    continue;
                }

                int leftPixel = Unsafe.Add(ref data, row + pixelX);
                int rightPixel = Unsafe.Add(ref data, row + rx);
                sumL += leftPixel;
                sumR += rightPixel;
                sumLL += leftPixel * leftPixel;
                sumRR += rightPixel * rightPixel;
                sumLR += leftPixel * rightPixel;
                count++;
            }
        }

        if (count < 32)
        {
            return 0.0f;
        }

        double inv = 1.0 / count;
        double meanL = sumL * inv;
        double meanR = sumR * inv;
        double varL = (sumLL * inv) - (meanL * meanL);
        double varR = (sumRR * inv) - (meanR * meanR);
        if (varL < MinVariance || varR < MinVariance)
        {
            return 0.0f;
        }

        double cov = (sumLR * inv) - (meanL * meanR);
        return (float)(cov / Math.Sqrt(varL * varR));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExpandRightHalf(ReadOnlySpan<byte> source, Span<byte> destination)
    {
        const int Half = FrameGeometry.HalfWidth;
        ref byte src = ref MemoryMarshal.GetReference(source);
        ref byte dst = ref MemoryMarshal.GetReference(destination);

        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            int row = pixelY * FrameGeometry.Width;
            for (int pixelX = 0; pixelX < Half; pixelX++)
            {
                byte p0 = Unsafe.Add(ref src, row + Half + pixelX);
                byte p1 = pixelX + 1 < Half ? Unsafe.Add(ref src, row + Half + pixelX + 1) : p0;
                Unsafe.Add(ref dst, row + (pixelX * 2)) = p0;
                Unsafe.Add(ref dst, row + (pixelX * 2) + 1) = (byte)((p0 + p1 + 1) >> 1);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ExpandRightHalfRgbInPlace(Span<float> rgbFrame)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(rgbFrame.Length, FrameGeometry.RgbFloatCount, nameof(rgbFrame));
        const int Half = FrameGeometry.HalfWidth;
        const int HalfFloats = Half * 3;
        const int RowFloats = FrameGeometry.Width * 3;
        Span<float> rowCopy = stackalloc float[HalfFloats];
        ref float data = ref MemoryMarshal.GetReference(rgbFrame);

        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            int row = pixelY * RowFloats;
            rgbFrame.Slice(row + HalfFloats, HalfFloats).CopyTo(rowCopy);
            for (int pixelX = 0; pixelX < Half; pixelX++)
            {
                int src0 = pixelX * 3;
                int src1 = pixelX + 1 < Half ? src0 + 3 : src0;
                int dst0 = row + (pixelX * 6);
                float r0 = rowCopy[src0];
                float g0 = rowCopy[src0 + 1];
                float b0 = rowCopy[src0 + 2];
                Unsafe.Add(ref data, dst0) = r0;
                Unsafe.Add(ref data, dst0 + 1) = g0;
                Unsafe.Add(ref data, dst0 + 2) = b0;
                Unsafe.Add(ref data, dst0 + 3) = (r0 + rowCopy[src1]) * 0.5f;
                Unsafe.Add(ref data, dst0 + 4) = (g0 + rowCopy[src1 + 1]) * 0.5f;
                Unsafe.Add(ref data, dst0 + 5) = (b0 + rowCopy[src1 + 2]) * 0.5f;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ExpandRightHalfInPlace(Span<byte> frame)
    {
        const int Half = FrameGeometry.HalfWidth;
        Span<byte> rowCopy = stackalloc byte[Half];
        ref byte data = ref MemoryMarshal.GetReference(frame);

        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            int row = pixelY * FrameGeometry.Width;
            frame.Slice(row + Half, Half).CopyTo(rowCopy);
            for (int pixelX = 0; pixelX < Half; pixelX++)
            {
                byte p0 = rowCopy[pixelX];
                byte p1 = pixelX + 1 < Half ? rowCopy[pixelX + 1] : p0;
                Unsafe.Add(ref data, row + (pixelX * 2)) = p0;
                Unsafe.Add(ref data, row + (pixelX * 2) + 1) = (byte)((p0 + p1 + 1) >> 1);
            }
        }
    }
}
