using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal static class EgoMotionEstimator
{
    private const float MinTextureGradient = 3.2f;
    private const float SceneCutResidualFloor = 24.0f;
    private const float SceneCutBlockRatio = 0.54f;
    private const float SceneCutBlockResidual = 20.0f;
    private const float SkipAffineResidual = 3.0f;
    private const float MaxRadialZoom = 0.06f;
    private const float MaxRollRadians = 0.12f;

    public static EgoMotionEstimate Estimate(ImagePyramid previous, ImagePyramid current)
    {
        float texture = MeasureCentralTexture(current.Level0);
        if (texture < MinTextureGradient)
        {
            return new EgoMotionEstimate(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, IsSceneCut: false, MeanResidual: 0.0f);
        }

        (int cDx, int cDy) = SearchLevel2(previous.Level2, current.Level2);
        (int mDx, int mDy) = SearchLevel1(previous.Level1, current.Level1, cDx * 2, cDy * 2);
        (float fineX, float fineY, long bestSad, long zeroSad, int sampleCount) = SearchLevel0(previous.Level0, current.Level0, mDx * 2, mDy * 2);

        float meanResidual = sampleCount > 0 ? (float)bestSad / sampleCount : 0.0f;
        float zeroMean = sampleCount > 0 ? (float)zeroSad / sampleCount : 0.0f;
        float improvement = zeroSad > 0 ? Math.Clamp(1.0f - ((float)bestSad / zeroSad), 0.0f, 1.0f) : 0.0f;

        if (meanResidual >= SceneCutResidualFloor
            && bestSad > (long)(zeroSad * 0.68f)
            && !PerimeterIsStatic(previous.Level0, current.Level0)
            && MeasureChangedBlockFraction(previous.Level0, current.Level0, (int)MathF.Round(fineX), (int)MathF.Round(fineY)) >= SceneCutBlockRatio)
        {
            return new EgoMotionEstimate(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, IsSceneCut: true, MeanResidual: meanResidual);
        }

        float zoom = 0.0f;
        float roll = 0.0f;
        if (meanResidual >= SkipAffineResidual)
        {
            zoom = EstimateRadialZoom(previous.Level0, current.Level0, fineX, fineY);
            roll = EstimateRoll(previous.Level0, current.Level0, fineX, fineY, zoom);
        }

        if ((MathF.Abs(fineX) + MathF.Abs(fineY)) > 0.75f
            && MathF.Abs(roll) < 0.015f
            && PerimeterSupportsStaticCamera(previous.Level0, current.Level0, (int)MathF.Round(fineX), (int)MathF.Round(fineY)))
        {
            return new EgoMotionEstimate(0.0f, 0.0f, 0.0f, 0.0f, 0.85f, IsSceneCut: false, MeanResidual: zeroMean);
        }

        float confidence = Math.Clamp(texture / 14.0f * Math.Max(0.35f, improvement + (zeroMean < 3.0f ? 0.55f : 0.0f)), 0.0f, 1.0f);
        return new EgoMotionEstimate(fineX, fineY, zoom, roll, confidence, IsSceneCut: false, MeanResidual: meanResidual);
    }

    private static (int Dx, int Dy) SearchLevel2(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr)
    {
        const int Width = FrameGeometry.QuarterWidth;
        const int X0 = 8;
        const int Y0 = 3;
        const int RoiW = 16;
        const int RoiH = 12;

        long bestSad = long.MaxValue;
        int bestDx = 0;
        int bestDy = 0;

        for (int dy = -3; dy <= 3; dy++)
        {
            for (int dx = -5; dx <= 5; dx++)
            {
                long sad = ComputeRoiSad(prev, curr, Width, X0, Y0, RoiW, RoiH, dx, dy);
                long bias = (Math.Abs(dx) + Math.Abs(dy)) * 2L;
                if (sad + bias < bestSad)
                {
                    bestSad = sad + bias;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        return (bestDx, bestDy);
    }

    private static (int Dx, int Dy) SearchLevel1(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, int initDx, int initDy)
    {
        const int Width = FrameGeometry.HalfWidth;
        const int X0 = 16;
        const int Y0 = 6;
        const int RoiW = 32;
        const int RoiH = 24;

        int minDx = Math.Max(-10, initDx - 2);
        int maxDx = Math.Min(10, initDx + 2);
        int minDy = Math.Max(-6, initDy - 2);
        int maxDy = Math.Min(6, initDy + 2);

        long bestSad = long.MaxValue;
        int bestDx = Math.Clamp(initDx, minDx, maxDx);
        int bestDy = Math.Clamp(initDy, minDy, maxDy);

        for (int dy = minDy; dy <= maxDy; dy++)
        {
            for (int dx = minDx; dx <= maxDx; dx++)
            {
                long sad = ComputeRoiSad(prev, curr, Width, X0, Y0, RoiW, RoiH, dx, dy);
                long bias = (Math.Abs(dx) + Math.Abs(dy)) * 4L;
                if (sad + bias < bestSad)
                {
                    bestSad = sad + bias;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        return (bestDx, bestDy);
    }

    private static (float ShiftX, float ShiftY, long BestSad, long ZeroSad, int SampleCount) SearchLevel0(
        ReadOnlySpan<byte> prev,
        ReadOnlySpan<byte> curr,
        int initDx,
        int initDy)
    {
        const int Width = FrameGeometry.Width;
        const int X0 = 24;
        const int Y0 = 12;
        const int RoiW = 80;
        const int RoiH = 48;

        int minDx = Math.Max(-20, initDx - 1);
        int maxDx = Math.Min(20, initDx + 1);
        int minDy = Math.Max(-12, initDy - 1);
        int maxDy = Math.Min(12, initDy + 1);

        Span<long> grid = stackalloc long[9];
        int spanX = maxDx - minDx + 1;
        long bestSad = long.MaxValue;
        int bestDx = Math.Clamp(initDx, minDx, maxDx);
        int bestDy = Math.Clamp(initDy, minDy, maxDy);
        long zeroSad = -1;

        for (int dy = minDy; dy <= maxDy; dy++)
        {
            for (int dx = minDx; dx <= maxDx; dx++)
            {
                long sad = ComputeRoiSad(prev, curr, Width, X0, Y0, RoiW, RoiH, dx, dy);
                grid[((dy - minDy) * spanX) + (dx - minDx)] = sad;
                if (dx == 0 && dy == 0)
                {
                    zeroSad = sad;
                }

                if (sad < bestSad)
                {
                    bestSad = sad;
                    bestDx = dx;
                    bestDy = dy;
                }
            }
        }

        if (zeroSad < 0)
        {
            zeroSad = ComputeRoiSad(prev, curr, Width, X0, Y0, RoiW, RoiH, 0, 0);
        }

        float subX = bestDx is -20 or 20
            ? 0.0f
            : ParabolicSubpixel(
                LookupOrCompute(grid, minDx, maxDx, minDy, maxDy, spanX, bestDx - 1, bestDy, prev, curr, Width, X0, Y0, RoiW, RoiH),
                bestSad,
                LookupOrCompute(grid, minDx, maxDx, minDy, maxDy, spanX, bestDx + 1, bestDy, prev, curr, Width, X0, Y0, RoiW, RoiH));
        float subY = bestDy is -12 or 12
            ? 0.0f
            : ParabolicSubpixel(
                LookupOrCompute(grid, minDx, maxDx, minDy, maxDy, spanX, bestDx, bestDy - 1, prev, curr, Width, X0, Y0, RoiW, RoiH),
                bestSad,
                LookupOrCompute(grid, minDx, maxDx, minDy, maxDy, spanX, bestDx, bestDy + 1, prev, curr, Width, X0, Y0, RoiW, RoiH));

        return (bestDx + subX, bestDy + subY, bestSad, zeroSad, RoiW * RoiH);
    }

    private static long LookupOrCompute(
        ReadOnlySpan<long> grid,
        int minDx,
        int maxDx,
        int minDy,
        int maxDy,
        int spanX,
        int dx,
        int dy,
        ReadOnlySpan<byte> prev,
        ReadOnlySpan<byte> curr,
        int width,
        int x0,
        int y0,
        int roiW,
        int roiH) =>
        dx >= minDx && dx <= maxDx && dy >= minDy && dy <= maxDy
            ? grid[((dy - minDy) * spanX) + (dx - minDx)]
            : ComputeRoiSad(prev, curr, width, x0, y0, roiW, roiH, dx, dy);

    private static float EstimateRadialZoom(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, float shiftX, float shiftY)
    {
        float bestZoom = 0.0f;
        long bestCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, 0.0f, 0.0f);
        long baseCost = bestCost;

        ReadOnlySpan<float> candidates = [-0.04f, -0.02f, 0.02f, 0.04f];
        foreach (float zoom in candidates)
        {
            long cost = EvaluateAffineCost(prev, curr, shiftX, shiftY, zoom, 0.0f);
            if (cost < bestCost)
            {
                bestCost = cost;
                bestZoom = zoom;
            }
        }

        if (bestZoom == 0.0f || bestCost > (long)(baseCost * 0.94f))
        {
            return 0.0f;
        }

        const float Step = 0.01f;
        long leftCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, bestZoom - Step, 0.0f);
        long rightCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, bestZoom + Step, 0.0f);
        float sub = ParabolicSubpixel(leftCost, bestCost, rightCost);
        return Math.Clamp(bestZoom + (sub * Step), -MaxRadialZoom, MaxRadialZoom);
    }

    private static float EstimateRoll(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, float shiftX, float shiftY, float zoom)
    {
        float bestRoll = 0.0f;
        long bestCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, zoom, 0.0f);
        long baseCost = bestCost;

        ReadOnlySpan<float> candidates = [-0.09f, -0.06f, -0.03f, 0.03f, 0.06f, 0.09f];
        foreach (float roll in candidates)
        {
            long cost = EvaluateAffineCost(prev, curr, shiftX, shiftY, zoom, roll);
            if (cost < bestCost)
            {
                bestCost = cost;
                bestRoll = roll;
            }
        }

        if (bestRoll == 0.0f || bestCost > (long)(baseCost * 0.90f))
        {
            return 0.0f;
        }

        const float Step = 0.015f;
        long leftCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, zoom, bestRoll - Step);
        long rightCost = EvaluateAffineCost(prev, curr, shiftX, shiftY, zoom, bestRoll + Step);
        float sub = ParabolicSubpixel(leftCost, bestCost, rightCost);
        return Math.Clamp(bestRoll + (sub * Step), -MaxRollRadians, MaxRollRadians);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long EvaluateAffineCost(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, float shiftX, float shiftY, float zoom, float roll)
    {
        const float Cx = FrameGeometry.Width * 0.5f;
        const float Cy = FrameGeometry.Height * 0.5f;
        const int MaxX = FrameGeometry.Width - 2;
        const int MaxY = FrameGeometry.Height - 2;
        const int Stride = 6;
        const float Scale = 65536.0f;

        int stepXX = (int)((1.0f - zoom) * Stride * Scale);
        int stepYX = (int)(-roll * Stride * Scale);

        long total = 0;
        ref byte prevRef = ref MemoryMarshal.GetReference(prev);
        ref byte currRef = ref MemoryMarshal.GetReference(curr);

        for (int pixelY = 10; pixelY < FrameGeometry.Height - 10; pixelY += Stride)
        {
            float dy = pixelY - Cy;
            int currRow = pixelY * FrameGeometry.Width;
            int pxFixed = (int)((14.0f - shiftX - (zoom * (14.0f - Cx)) + (roll * dy) + 0.5f) * Scale);
            int pyFixed = (int)((pixelY - shiftY - (zoom * dy) - (roll * (14.0f - Cx)) + 0.5f) * Scale);

            for (int pixelX = 14; pixelX < FrameGeometry.Width - 14; pixelX += Stride)
            {
                int px = pxFixed >> 16;
                int py = pyFixed >> 16;
                pxFixed += stepXX;
                pyFixed += stepYX;

                if (px is < 1 or > MaxX || py is < 1 or > MaxY)
                {
                    continue;
                }

                total += Math.Abs(Unsafe.Add(ref currRef, currRow + pixelX) - Unsafe.Add(ref prevRef, (py * FrameGeometry.Width) + px));
            }
        }

        return total;
    }

    private static bool PerimeterIsStatic(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr)
    {
        int calmZones = 0;
        if (ZoneMeanDiff(prev, curr, 16, 2, 96, 8) < 10.0f)
        {
            calmZones++;
        }

        if (ZoneMeanDiff(prev, curr, 2, 10, 16, 52) < 10.0f)
        {
            calmZones++;
        }

        if (ZoneMeanDiff(prev, curr, 110, 10, 16, 52) < 10.0f)
        {
            calmZones++;
        }

        if (ZoneMeanDiff(prev, curr, 16, 62, 96, 8) < 10.0f)
        {
            calmZones++;
        }

        return calmZones >= 2;
    }

    private static float ZoneMeanDiff(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, int x0, int y0, int roiW, int roiH) =>
        (float)ComputeRoiSad(prev, curr, FrameGeometry.Width, x0, y0, roiW, roiH, 0, 0) / (roiW * roiH);

    private static bool PerimeterSupportsStaticCamera(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, int dx, int dy)
    {
        int staticVotes = 0;
        int texturedZones = 0;
        CheckPerimeterZone(prev, curr, 20, 4, 88, 10, dx, dy, ref staticVotes, ref texturedZones);
        CheckPerimeterZone(prev, curr, 4, 14, 18, 44, dx, dy, ref staticVotes, ref texturedZones);
        CheckPerimeterZone(prev, curr, 106, 14, 18, 44, dx, dy, ref staticVotes, ref texturedZones);
        CheckPerimeterZone(prev, curr, 24, 58, 80, 10, dx, dy, ref staticVotes, ref texturedZones);

        return texturedZones >= 2 && staticVotes >= Math.Max(2, texturedZones - 1);
    }

    private static void CheckPerimeterZone(
        ReadOnlySpan<byte> prev,
        ReadOnlySpan<byte> curr,
        int x0,
        int y0,
        int roiW,
        int roiH,
        int dx,
        int dy,
        ref int staticVotes,
        ref int texturedZones)
    {
        int sx0 = Math.Max(x0, Math.Max(0, dx));
        int sy0 = Math.Max(y0, Math.Max(0, dy));
        int sx1 = Math.Min(x0 + roiW, FrameGeometry.Width + Math.Min(0, dx));
        int sy1 = Math.Min(y0 + roiH, FrameGeometry.Height + Math.Min(0, dy));
        int overlapWidth = sx1 - sx0;
        int overlapHeight = sy1 - sy0;
        if (overlapWidth < 8 || overlapHeight < 6)
        {
            return;
        }

        long zeroSad = ComputeRoiSad(prev, curr, FrameGeometry.Width, sx0, sy0, overlapWidth, overlapHeight, 0, 0);
        long shiftSad = ComputeRoiSad(prev, curr, FrameGeometry.Width, sx0, sy0, overlapWidth, overlapHeight, dx, dy);
        int pixels = overlapWidth * overlapHeight;
        if (shiftSad < pixels * 4L && zeroSad < pixels * 4L)
        {
            return;
        }

        texturedZones++;
        if (zeroSad * 10L <= shiftSad * 7L)
        {
            staticVotes++;
        }
    }

    private static float MeasureChangedBlockFraction(ReadOnlySpan<byte> prev, ReadOnlySpan<byte> curr, int dx, int dy)
    {
        int changed = 0;
        int total = 0;

        for (int row = 1; row < FrameGeometry.GridRows - 1; row++)
        {
            int pixelY = row * FrameGeometry.CellSize;
            int py = pixelY - dy;
            if (py < 0 || py + FrameGeometry.CellSize > FrameGeometry.Height)
            {
                continue;
            }

            for (int col = 1; col < FrameGeometry.GridColumns - 1; col++)
            {
                int pixelX = col * FrameGeometry.CellSize;
                int px = pixelX - dx;
                if (px < 0 || px + FrameGeometry.CellSize > FrameGeometry.Width)
                {
                    continue;
                }

                long sad = ComputeRoiSad(prev, curr, FrameGeometry.Width, pixelX, pixelY, FrameGeometry.CellSize, FrameGeometry.CellSize, dx, dy);
                total++;
                if (sad >= (long)(SceneCutBlockResidual * FrameGeometry.CellSize * FrameGeometry.CellSize))
                {
                    changed++;
                }
            }
        }

        return total > 0 ? (float)changed / total : 0.0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float MeasureCentralTexture(ReadOnlySpan<byte> frame)
    {
        ref byte data = ref MemoryMarshal.GetReference(frame);
        if (Avx2.IsSupported)
        {
            Vector256<ulong> acc = Vector256<ulong>.Zero;
            for (int pixelY = 12; pixelY < FrameGeometry.Height - 12; pixelY += 2)
            {
                int row = pixelY * FrameGeometry.Width;
                for (int pixelX = 16; pixelX < 112; pixelX += 32)
                {
                    var center = Vector256.LoadUnsafe(ref data, (nuint)(row + pixelX));
                    var right = Vector256.LoadUnsafe(ref data, (nuint)(row + pixelX + 1));
                    var down = Vector256.LoadUnsafe(ref data, (nuint)(row + FrameGeometry.Width + pixelX));
                    acc = Avx2.Add(acc, Avx2.SumAbsoluteDifferences(center, right).AsUInt64());
                    acc = Avx2.Add(acc, Avx2.SumAbsoluteDifferences(center, down).AsUInt64());
                }
            }

            long total = (long)(acc.GetElement(0) + acc.GetElement(1) + acc.GetElement(2) + acc.GetElement(3));
            return (float)total / (24 * 96 * 2);
        }

        long sum = 0;
        int count = 0;
        for (int pixelY = 12; pixelY < FrameGeometry.Height - 12; pixelY += 2)
        {
            int row = pixelY * FrameGeometry.Width;
            for (int pixelX = 20; pixelX < FrameGeometry.Width - 20; pixelX += 2)
            {
                int center = Unsafe.Add(ref data, row + pixelX);
                sum += Math.Abs(center - Unsafe.Add(ref data, row + pixelX + 1))
                    + Math.Abs(center - Unsafe.Add(ref data, row + FrameGeometry.Width + pixelX));
                count += 2;
            }
        }

        return count > 0 ? (float)sum / count : 0.0f;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long ComputeRoiSad(
        ReadOnlySpan<byte> prev,
        ReadOnlySpan<byte> curr,
        int stride,
        int x0,
        int y0,
        int roiW,
        int roiH,
        int dx,
        int dy)
    {
        ref byte prevBase = ref MemoryMarshal.GetReference(prev);
        ref byte currBase = ref MemoryMarshal.GetReference(curr);

        if (Avx2.IsSupported && roiW >= 32)
        {
            return ComputeRoiSadAvx2(ref prevBase, ref currBase, stride, x0, y0, roiW, roiH, dx, dy);
        }

        if (Sse2.IsSupported && roiW >= 16)
        {
            return ComputeRoiSadSse2(ref prevBase, ref currBase, stride, x0, y0, roiW, roiH, dx, dy);
        }

        long total = 0;
        for (int pixelY = 0; pixelY < roiH; pixelY++)
        {
            int currOffset = ((y0 + pixelY) * stride) + x0;
            int prevOffset = ((y0 + pixelY - dy) * stride) + (x0 - dx);
            for (int pixelX = 0; pixelX < roiW; pixelX++)
            {
                total += Math.Abs(Unsafe.Add(ref currBase, currOffset + pixelX) - Unsafe.Add(ref prevBase, prevOffset + pixelX));
            }
        }

        return total;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long ComputeRoiSadAvx2(
        ref byte prevBase,
        ref byte currBase,
        int stride,
        int x0,
        int y0,
        int roiW,
        int roiH,
        int dx,
        int dy)
    {
        Vector256<ulong> acc = Vector256<ulong>.Zero;
        Vector128<ulong> acc16 = Vector128<ulong>.Zero;
        int vec32Limit = roiW - (roiW % 32);
        int vec16Limit = roiW - (roiW % 16);
        long tail = 0;

        for (int pixelY = 0; pixelY < roiH; pixelY++)
        {
            int currOffset = ((y0 + pixelY) * stride) + x0;
            int prevOffset = ((y0 + pixelY - dy) * stride) + (x0 - dx);
            int pixelX = 0;
            for (; pixelX < vec32Limit; pixelX += 32)
            {
                var currentPixels = Vector256.LoadUnsafe(ref currBase, (nuint)(currOffset + pixelX));
                var previousPixels = Vector256.LoadUnsafe(ref prevBase, (nuint)(prevOffset + pixelX));
                acc = Avx2.Add(acc, Avx2.SumAbsoluteDifferences(currentPixels, previousPixels).AsUInt64());
            }

            if (pixelX < vec16Limit)
            {
                var c16 = Vector128.LoadUnsafe(ref currBase, (nuint)(currOffset + pixelX));
                var p16 = Vector128.LoadUnsafe(ref prevBase, (nuint)(prevOffset + pixelX));
                acc16 = Sse2.Add(acc16, Sse2.SumAbsoluteDifferences(c16, p16).AsUInt64());
                pixelX += 16;
            }

            for (; pixelX < roiW; pixelX++)
            {
                tail += Math.Abs(Unsafe.Add(ref currBase, currOffset + pixelX) - Unsafe.Add(ref prevBase, prevOffset + pixelX));
            }
        }

        return tail
            + (long)(acc.GetElement(0) + acc.GetElement(1) + acc.GetElement(2) + acc.GetElement(3)
                + acc16.GetElement(0) + acc16.GetElement(1));
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static long ComputeRoiSadSse2(
        ref byte prevBase,
        ref byte currBase,
        int stride,
        int x0,
        int y0,
        int roiW,
        int roiH,
        int dx,
        int dy)
    {
        Vector128<ulong> acc = Vector128<ulong>.Zero;
        int vecLimit = roiW - (roiW % 16);
        long tail = 0;

        for (int pixelY = 0; pixelY < roiH; pixelY++)
        {
            int currOffset = ((y0 + pixelY) * stride) + x0;
            int prevOffset = ((y0 + pixelY - dy) * stride) + (x0 - dx);
            int pixelX = 0;
            for (; pixelX < vecLimit; pixelX += 16)
            {
                var currentPixels = Vector128.LoadUnsafe(ref currBase, (nuint)(currOffset + pixelX));
                var previousPixels = Vector128.LoadUnsafe(ref prevBase, (nuint)(prevOffset + pixelX));
                acc = Sse2.Add(acc, Sse2.SumAbsoluteDifferences(currentPixels, previousPixels).AsUInt64());
            }

            for (; pixelX < roiW; pixelX++)
            {
                tail += Math.Abs(Unsafe.Add(ref currBase, currOffset + pixelX) - Unsafe.Add(ref prevBase, prevOffset + pixelX));
            }
        }

        return tail + (long)(acc.GetElement(0) + acc.GetElement(1));
    }

    private static float ParabolicSubpixel(long minus, long center, long plus)
    {
        double denom = minus - (2.0 * center) + plus;
        return denom <= 1e-3 ? 0.0f : Math.Clamp((float)(0.5 * (minus - plus) / denom), -0.5f, 0.5f);
    }
}
