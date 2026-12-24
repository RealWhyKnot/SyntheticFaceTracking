using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal static class ResidualGridAccumulator
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Accumulate(
        ReadOnlySpan<byte> previous,
        ReadOnlySpan<byte> current,
        EgoMotionEstimate ego,
        int noiseInt,
        int gradQ8,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(previous.Length, FrameGeometry.PixelCount, nameof(previous));
        ArgumentOutOfRangeException.ThrowIfLessThan(current.Length, FrameGeometry.PixelCount, nameof(current));

        Array.Clear(rawMotionInt);
        Array.Clear(gradInt);
        Array.Clear(lumaInt);

        ref byte prevRef = ref MemoryMarshal.GetReference(previous);
        ref byte currRef = ref MemoryMarshal.GetReference(current);

        if (Avx2.IsSupported)
        {
            if (MathF.Abs(ego.RadialZoom) < 0.002f && MathF.Abs(ego.Roll) < 0.002f)
            {
                AccumulateTranslationAvx2(ref prevRef, ref currRef, ego.ShiftX, ego.ShiftY, noiseInt, gradQ8, rawMotionInt, gradInt, lumaInt);
            }
            else
            {
                AccumulateAffineAvx2(ref prevRef, ref currRef, ego, noiseInt, gradQ8, rawMotionInt, gradInt, lumaInt);
            }
        }
        else
        {
            AccumulateAffineFixedPoint(ref prevRef, ref currRef, ego, noiseInt, gradQ8, rawMotionInt, gradInt, lumaInt);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateTranslationAvx2(
        ref byte prevRef,
        ref byte currRef,
        float shiftX,
        float shiftY,
        int noiseInt,
        int gradQ8,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        float offX = -shiftX;
        float offY = -shiftY;
        int wholeX = (int)MathF.Floor(offX);
        int wholeY = (int)MathF.Floor(offY);
        int ax = (int)MathF.Round((offX - wholeX) * 16.0f);
        int ay = (int)MathF.Round((offY - wholeY) * 16.0f);
        if (ax == 16)
        {
            ax = 0;
            wholeX++;
        }

        if (ay == 16)
        {
            ay = 0;
            wholeY++;
        }

        bool exactInt = ax == 0 && ay == 0;
        short w00S = (short)(((16 - ax) * (16 - ay)) >> 1);
        short w10S = (short)((ax * (16 - ay)) >> 1);
        short w01S = (short)(((16 - ax) * ay) >> 1);
        short w11S = (short)(128 - w00S - w10S - w01S);
        var w00 = Vector256.Create(w00S);
        var w10 = Vector256.Create(w10S);
        var w01 = Vector256.Create(w01S);
        var w11 = Vector256.Create(w11S);
        var round64 = Vector256.Create((short)64);
        var noiseVec = Vector256.Create((short)noiseInt);
        var gradVec = Vector256.Create((short)gradQ8);
        Vector256<short> zero = Vector256<short>.Zero;

        int maxSrcX = exactInt ? FrameGeometry.Width - 16 : FrameGeometry.Width - 17;
        int maxSrcY = exactInt ? FrameGeometry.Height - 1 : FrameGeometry.Height - 2;

        for (int pixelY = 1; pixelY < FrameGeometry.Height - 1; pixelY++)
        {
            AccumulateTranslationRowAvx2(
                ref prevRef,
                ref currRef,
                pixelY,
                wholeX,
                wholeY,
                maxSrcX,
                maxSrcY,
                exactInt,
                w00,
                w10,
                w01,
                w11,
                round64,
                noiseVec,
                gradVec,
                zero,
                rawMotionInt,
                gradInt,
                lumaInt);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateTranslationRowAvx2(
        ref byte prevRef,
        ref byte currRef,
        int pixelY,
        int wholeX,
        int wholeY,
        int maxSrcX,
        int maxSrcY,
        bool exactInt,
        Vector256<short> w00,
        Vector256<short> w10,
        Vector256<short> w01,
        Vector256<short> w11,
        Vector256<short> round64,
        Vector256<short> noiseVec,
        Vector256<short> gradVec,
        Vector256<short> zero,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        int row = pixelY * FrameGeometry.Width;
        int cellRow = (pixelY >> 3) * FrameGeometry.GridColumns;
        int sy = pixelY + wholeY;
        bool yValid = sy >= 0 && sy <= maxSrcY;

        for (int colPair = 0; colPair < FrameGeometry.GridColumns; colPair += 2)
        {
            int pixelX = colPair * FrameGeometry.CellSize;
            int idx = row + pixelX;
            Vector256<short> cur = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)idx));
            Vector256<short> gx = Avx2.Abs(Avx2.Subtract(
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx + (colPair == FrameGeometry.GridColumns - 2 ? 0 : 1)))),
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx - (colPair == 0 ? 0 : 1)))))).AsInt16();
            Vector256<short> gy = Avx2.Abs(Avx2.Subtract(
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx + FrameGeometry.Width))),
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx - FrameGeometry.Width))))).AsInt16();
            Vector256<short> grad = Avx2.ShiftRightLogical(Avx2.Add(gx, gy), 1);

            AddCellPair(lumaInt, cellRow + colPair, cur);
            AddCellPair(gradInt, cellRow + colPair, grad);

            int sx = pixelX + wholeX;
            if (!yValid || sx < 0 || sx > maxSrcX)
            {
                continue;
            }

            int srcIdx = (sy * FrameGeometry.Width) + sx;
            Vector256<short> warped = exactInt
                ? Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref prevRef, (nuint)srcIdx))
                : InterpolateAvx2(ref prevRef, srcIdx, w00, w10, w01, w11, round64);

            Vector256<short> diff = Avx2.Abs(Avx2.Subtract(cur, warped)).AsInt16();
            Vector256<short> gradMargin = Avx2.ShiftRightLogical(Avx2.MultiplyLow(grad, gradVec), 8);
            Vector256<short> excess = Avx2.Max(zero, Avx2.Subtract(diff, Avx2.Add(noiseVec, gradMargin)));
            AddCellPair(rawMotionInt, cellRow + colPair, excess);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static Vector256<short> InterpolateAvx2(
        ref byte prevRef,
        int srcIdx,
        Vector256<short> w00,
        Vector256<short> w10,
        Vector256<short> w01,
        Vector256<short> w11,
        Vector256<short> round64)
    {
        Vector256<short> p00 = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref prevRef, (nuint)srcIdx));
        Vector256<short> p10 = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref prevRef, (nuint)(srcIdx + 1)));
        Vector256<short> p01 = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref prevRef, (nuint)(srcIdx + FrameGeometry.Width)));
        Vector256<short> p11 = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref prevRef, (nuint)(srcIdx + FrameGeometry.Width + 1)));
        Vector256<short> top = Avx2.Add(Avx2.MultiplyLow(p00, w00), Avx2.MultiplyLow(p10, w10));
        Vector256<short> bot = Avx2.Add(Avx2.MultiplyLow(p01, w01), Avx2.MultiplyLow(p11, w11));
        return Avx2.ShiftRightLogical(Avx2.Add(Avx2.Add(top, bot), round64), 7);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AddCellPair(int[] grid, int cellIndex, Vector256<short> values)
    {
        Vector256<int> pairSums = Avx2.MultiplyAddAdjacent(values, Vector256<short>.One);
        Vector128<int> lo = pairSums.GetLower();
        Vector128<int> hi = pairSums.GetUpper();
        grid[cellIndex] += lo.GetElement(0) + lo.GetElement(1) + lo.GetElement(2) + lo.GetElement(3);
        grid[cellIndex + 1] += hi.GetElement(0) + hi.GetElement(1) + hi.GetElement(2) + hi.GetElement(3);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AccumulateAffineAvx2(
        ref byte prevRef,
        ref byte currRef,
        EgoMotionEstimate ego,
        int noiseInt,
        int gradQ8,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        const float Scale = 65536.0f;
        int stepXX = (int)((1.0f - ego.RadialZoom) * Scale);
        int stepYX = (int)(-ego.Roll * Scale);
        var noiseVec = Vector256.Create((short)noiseInt);
        var gradVec = Vector256.Create((short)gradQ8);

        fixed (byte* prevPtr = &prevRef)
        {
            for (int pixelY = 1; pixelY < FrameGeometry.Height - 1; pixelY++)
            {
                AccumulateAffineRowAvx2(
                    prevPtr,
                    ref currRef,
                    pixelY,
                    ego,
                    stepXX,
                    stepYX,
                    noiseVec,
                    gradVec,
                    rawMotionInt,
                    gradInt,
                    lumaInt);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static unsafe void AccumulateAffineRowAvx2(
        byte* prevPtr,
        ref byte currRef,
        int pixelY,
        EgoMotionEstimate ego,
        int stepXX,
        int stepYX,
        Vector256<short> noiseVec,
        Vector256<short> gradVec,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        const float Cx = FrameGeometry.Width * 0.5f;
        const float Cy = FrameGeometry.Height * 0.5f;
        const float Scale = 65536.0f;
        const byte UnpackOrder = 0xD8;

        int row = pixelY * FrameGeometry.Width;
        int cellRow = (pixelY >> 3) * FrameGeometry.GridColumns;
        float dy = pixelY - Cy;
        int baseSrcX = (int)((-ego.ShiftX + (ego.RadialZoom * Cx) + (ego.Roll * dy)) * Scale);
        int baseSrcY = (int)((pixelY - ego.ShiftY - (ego.RadialZoom * dy) + (ego.Roll * Cx)) * Scale);

        var lanes = Vector256.Create(0, 1, 2, 3, 4, 5, 6, 7);
        Vector256<int> sxVec = Avx2.Add(Vector256.Create(baseSrcX), Avx2.MultiplyLow(lanes, Vector256.Create(stepXX)));
        Vector256<int> syVec = Avx2.Add(Vector256.Create(baseSrcY), Avx2.MultiplyLow(lanes, Vector256.Create(stepYX)));
        var stepX8 = Vector256.Create(stepXX * 8);
        var stepY8 = Vector256.Create(stepYX * 8);
        Vector256<short> zero = Vector256<short>.Zero;

        for (int colPair = 0; colPair < FrameGeometry.GridColumns; colPair += 2)
        {
            int idx = row + (colPair * FrameGeometry.CellSize);
            Vector256<short> cur = Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)idx));
            Vector256<short> gx = Avx2.Abs(Avx2.Subtract(
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx + (colPair == FrameGeometry.GridColumns - 2 ? 0 : 1)))),
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx - (colPair == 0 ? 0 : 1)))))).AsInt16();
            Vector256<short> gy = Avx2.Abs(Avx2.Subtract(
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx + FrameGeometry.Width))),
                Avx2.ConvertToVector256Int16(Vector128.LoadUnsafe(ref currRef, (nuint)(idx - FrameGeometry.Width))))).AsInt16();
            Vector256<short> grad = Avx2.ShiftRightLogical(Avx2.Add(gx, gy), 1);

            AddCellPair(lumaInt, cellRow + colPair, cur);
            AddCellPair(gradInt, cellRow + colPair, grad);

            Vector256<int> lo = SampleAffineEightAvx2(prevPtr, sxVec, syVec, out Vector256<int> maskLo);
            sxVec = Avx2.Add(sxVec, stepX8);
            syVec = Avx2.Add(syVec, stepY8);
            Vector256<int> hi = SampleAffineEightAvx2(prevPtr, sxVec, syVec, out Vector256<int> maskHi);
            sxVec = Avx2.Add(sxVec, stepX8);
            syVec = Avx2.Add(syVec, stepY8);

            Vector256<short> warped = Avx2.Permute4x64(Avx2.PackSignedSaturate(lo, hi).AsInt64(), UnpackOrder).AsInt16();
            Vector256<short> inBounds = Avx2.Permute4x64(Avx2.PackSignedSaturate(maskLo, maskHi).AsInt64(), UnpackOrder).AsInt16();

            Vector256<short> diff = Avx2.Abs(Avx2.Subtract(cur, warped)).AsInt16();
            Vector256<short> gradMargin = Avx2.ShiftRightLogical(Avx2.MultiplyLow(grad, gradVec), 8);
            Vector256<short> excess = Avx2.And(Avx2.Max(zero, Avx2.Subtract(diff, Avx2.Add(noiseVec, gradMargin))), inBounds);
            AddCellPair(rawMotionInt, cellRow + colPair, excess);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static unsafe Vector256<int> SampleAffineEightAvx2(
        byte* prevPtr,
        Vector256<int> sxVec,
        Vector256<int> syVec,
        out Vector256<int> inBounds)
    {
        var negOne = Vector256.Create(-1);
        var maxXPlusOne = Vector256.Create(((FrameGeometry.Width - 2) << 16) + 1);
        var maxYPlusOne = Vector256.Create(((FrameGeometry.Height - 2) << 16) + 1);
        var maxSafeIdxPlusOne = Vector256.Create(FrameGeometry.PixelCount - FrameGeometry.Width - 3);
        var vecWidth = Vector256.Create(FrameGeometry.Width);
        var vec15 = Vector256.Create(15);
        var vec255 = Vector256.Create(255);
        var vec128 = Vector256.Create(128);

        Vector256<int> x0 = Avx2.ShiftRightArithmetic(sxVec, 16);
        Vector256<int> y0 = Avx2.ShiftRightArithmetic(syVec, 16);
        Vector256<int> byteIdx = Avx2.Add(Avx2.MultiplyLow(y0, vecWidth), x0);

        Vector256<int> xOk = Avx2.And(Avx2.CompareGreaterThan(sxVec, negOne), Avx2.CompareGreaterThan(maxXPlusOne, sxVec));
        Vector256<int> yOk = Avx2.And(Avx2.CompareGreaterThan(syVec, negOne), Avx2.CompareGreaterThan(maxYPlusOne, syVec));
        inBounds = Avx2.And(Avx2.And(xOk, yOk), Avx2.CompareGreaterThan(maxSafeIdxPlusOne, byteIdx));

        Vector256<int> safeIdx = Avx2.And(byteIdx, inBounds);
        Vector256<int> topPair = Avx2.GatherVector256((int*)prevPtr, safeIdx, 1);
        Vector256<int> botPair = Avx2.GatherVector256((int*)(prevPtr + FrameGeometry.Width), safeIdx, 1);

        Vector256<int> fx = Avx2.And(Avx2.ShiftRightArithmetic(sxVec, 12), vec15);
        Vector256<int> fy = Avx2.And(Avx2.ShiftRightArithmetic(syVec, 12), vec15);

        Vector256<int> p00 = Avx2.And(topPair, vec255);
        Vector256<int> p10 = Avx2.And(Avx2.ShiftRightLogical(topPair, 8), vec255);
        Vector256<int> p01 = Avx2.And(botPair, vec255);
        Vector256<int> p11 = Avx2.And(Avx2.ShiftRightLogical(botPair, 8), vec255);

        Vector256<int> top = Avx2.Add(Avx2.ShiftLeftLogical(p00, 4), Avx2.MultiplyLow(Avx2.Subtract(p10, p00), fx));
        Vector256<int> bot = Avx2.Add(Avx2.ShiftLeftLogical(p01, 4), Avx2.MultiplyLow(Avx2.Subtract(p11, p01), fx));
        return Avx2.ShiftRightArithmetic(Avx2.Add(Avx2.Add(Avx2.ShiftLeftLogical(top, 4), Avx2.MultiplyLow(Avx2.Subtract(bot, top), fy)), vec128), 8);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateAffineFixedPoint(
        ref byte prevRef,
        ref byte currRef,
        EgoMotionEstimate ego,
        int noiseInt,
        int gradQ8,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        const float Scale = 65536.0f;
        int stepXX = (int)((1.0f - ego.RadialZoom) * Scale);
        int stepYX = (int)(-ego.Roll * Scale);

        for (int pixelY = 1; pixelY < FrameGeometry.Height - 1; pixelY++)
        {
            AccumulateAffineRow(ref prevRef, ref currRef, pixelY, ego, stepXX, stepYX, noiseInt, gradQ8, rawMotionInt, gradInt, lumaInt);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void AccumulateAffineRow(
        ref byte prevRef,
        ref byte currRef,
        int pixelY,
        EgoMotionEstimate ego,
        int stepXX,
        int stepYX,
        int noiseInt,
        int gradQ8,
        int[] rawMotionInt,
        int[] gradInt,
        int[] lumaInt)
    {
        const float Cx = FrameGeometry.Width * 0.5f;
        const float Cy = FrameGeometry.Height * 0.5f;
        const float Scale = 65536.0f;
        const int MaxFixedX = (FrameGeometry.Width - 2) << 16;
        const int MaxFixedY = (FrameGeometry.Height - 2) << 16;

        int row = pixelY * FrameGeometry.Width;
        int cellRow = (pixelY >> 3) * FrameGeometry.GridColumns;
        float dy = pixelY - Cy;
        int srcX = (int)((1.0f - ego.ShiftX - (ego.RadialZoom * (1.0f - Cx)) + (ego.Roll * dy)) * Scale);
        int srcY = (int)((pixelY - ego.ShiftY - (ego.RadialZoom * dy) - (ego.Roll * (1.0f - Cx))) * Scale);

        int cellMotion = 0;
        int cellGrad = 0;
        int cellLuma = 0;
        int currentCol = 0;

        for (int pixelX = 1; pixelX < FrameGeometry.Width - 1; pixelX++)
        {
            int col = pixelX >> 3;
            if (col != currentCol)
            {
                FlushCell(rawMotionInt, gradInt, lumaInt, cellRow + currentCol, ref cellMotion, ref cellGrad, ref cellLuma);
                currentCol = col;
            }

            int idx = row + pixelX;
            int cur = Unsafe.Add(ref currRef, idx);
            cellLuma += cur;
            int grad = (Math.Abs(Unsafe.Add(ref currRef, idx + 1) - Unsafe.Add(ref currRef, idx - 1))
                + Math.Abs(Unsafe.Add(ref currRef, idx + FrameGeometry.Width) - Unsafe.Add(ref currRef, idx - FrameGeometry.Width))) >> 1;
            cellGrad += grad;

            int sx = srcX;
            int sy = srcY;
            srcX += stepXX;
            srcY += stepYX;

            if ((uint)sx > MaxFixedX || (uint)sy > MaxFixedY)
            {
                continue;
            }

            int excess = Math.Abs(cur - SampleBilinearFixed(ref prevRef, sx, sy)) - (noiseInt + ((grad * gradQ8) >> 8));
            if (excess > 0)
            {
                cellMotion += excess;
            }
        }

        FlushCell(rawMotionInt, gradInt, lumaInt, cellRow + currentCol, ref cellMotion, ref cellGrad, ref cellLuma);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FlushCell(int[] rawMotionInt, int[] gradInt, int[] lumaInt, int cell, ref int motion, ref int grad, ref int luma)
    {
        rawMotionInt[cell] += motion;
        gradInt[cell] += grad;
        lumaInt[cell] += luma;
        motion = 0;
        grad = 0;
        luma = 0;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int SampleBilinearFixed(ref byte data, int fixedX, int fixedY)
    {
        int x0 = fixedX >> 16;
        int y0 = fixedY >> 16;
        int fx = (fixedX >> 12) & 15;
        int fy = (fixedY >> 12) & 15;
        int idx = (y0 * FrameGeometry.Width) + x0;

        int p00 = Unsafe.Add(ref data, idx);
        int p10 = Unsafe.Add(ref data, idx + 1);
        int p01 = Unsafe.Add(ref data, idx + FrameGeometry.Width);
        int p11 = Unsafe.Add(ref data, idx + FrameGeometry.Width + 1);

        int top = (p00 << 4) + ((p10 - p00) * fx);
        int bot = (p01 << 4) + ((p11 - p01) * fx);
        return ((top << 4) + ((bot - top) * fy) + 128) >> 8;
    }
}
