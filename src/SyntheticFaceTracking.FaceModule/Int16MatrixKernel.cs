using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal static class Int16MatrixKernel
{
    public const float WeightQuantMax = 12287.0f;

    private const float InputQuantMax = 2047.0f;
    private const int SafeSinglePassColumns = 672;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Multiply(
        int rows,
        int columns,
        short[] int16Values,
        float[] rowScales,
        ReadOnlySpan<float> input,
        ReadOnlySpan<float> bias,
        Span<float> output)
    {
        Span<short> qInput = columns <= 1024 ? stackalloc short[columns] : new short[columns];
        float inputScale = QuantizeInputAvx2(input, qInput);
        if (inputScale == 0.0f)
        {
            bias.CopyTo(output);
            return;
        }

        ref short qInRef = ref MemoryMarshal.GetReference(qInput);
        ref short valuesRef = ref MemoryMarshal.GetArrayDataReference(int16Values);
        int vectorLimit = columns - (columns % Vector256<short>.Count);
        int row = vectorLimit <= SafeSinglePassColumns
            ? MultiplyEightRowsFast(ref valuesRef, ref qInRef, rows, columns, vectorLimit, rowScales, inputScale, bias, output)
            : MultiplyEightRowsChunked(ref valuesRef, ref qInRef, rows, columns, vectorLimit, rowScales, inputScale, bias, output);

        for (; row < rows; row++)
        {
            ref short rowRef = ref Unsafe.Add(ref valuesRef, row * columns);
            output[row] = (DotVpmadd(ref rowRef, ref qInRef, columns, vectorLimit) * rowScales[row] * inputScale) + bias[row];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int MultiplyEightRowsFast(
        ref short valuesRef,
        ref short qInRef,
        int rows,
        int cols,
        int vectorLimit,
        float[] rowScales,
        float inputScale,
        ReadOnlySpan<float> bias,
        Span<float> output)
    {
        int row = 0;
        for (; row + 7 < rows; row += 8)
        {
            ref short r0 = ref Unsafe.Add(ref valuesRef, row * cols);
            ref short r1 = ref Unsafe.Add(ref r0, cols);
            ref short r2 = ref Unsafe.Add(ref r1, cols);
            ref short r3 = ref Unsafe.Add(ref r2, cols);
            ref short r4 = ref Unsafe.Add(ref r3, cols);
            ref short r5 = ref Unsafe.Add(ref r4, cols);
            ref short r6 = ref Unsafe.Add(ref r5, cols);
            ref short r7 = ref Unsafe.Add(ref r6, cols);

            Vector256<int> a0 = Vector256<int>.Zero;
            Vector256<int> a1 = Vector256<int>.Zero;
            Vector256<int> a2 = Vector256<int>.Zero;
            Vector256<int> a3 = Vector256<int>.Zero;
            Vector256<int> a4 = Vector256<int>.Zero;
            Vector256<int> a5 = Vector256<int>.Zero;
            Vector256<int> a6 = Vector256<int>.Zero;
            Vector256<int> a7 = Vector256<int>.Zero;

            for (int index = 0; index < vectorLimit; index += Vector256<short>.Count)
            {
                nuint offset = (nuint)index;
                var quantizedInput = Vector256.LoadUnsafe(ref qInRef, offset);
                a0 = Avx2.Add(a0, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r0, offset), quantizedInput));
                a1 = Avx2.Add(a1, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r1, offset), quantizedInput));
                a2 = Avx2.Add(a2, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r2, offset), quantizedInput));
                a3 = Avx2.Add(a3, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r3, offset), quantizedInput));
                a4 = Avx2.Add(a4, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r4, offset), quantizedInput));
                a5 = Avx2.Add(a5, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r5, offset), quantizedInput));
                a6 = Avx2.Add(a6, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r6, offset), quantizedInput));
                a7 = Avx2.Add(a7, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref r7, offset), quantizedInput));
            }

            FinalizeEight(ref r0, ref qInRef, vectorLimit, cols, row, rowScales, inputScale, bias, output, a0, a1, a2, a3, a4, a5, a6, a7);
        }

        return row;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinalizeEight(
        ref short r0,
        ref short qInRef,
        int vectorLimit,
        int cols,
        int row,
        float[] rowScales,
        float inputScale,
        ReadOnlySpan<float> bias,
        Span<float> output,
        Vector256<int> a0,
        Vector256<int> a1,
        Vector256<int> a2,
        Vector256<int> a3,
        Vector256<int> a4,
        Vector256<int> a5,
        Vector256<int> a6,
        Vector256<int> a7)
    {
        float s0 = Vector256.Sum(Avx.ConvertToVector256Single(a0));
        float s1 = Vector256.Sum(Avx.ConvertToVector256Single(a1));
        float s2 = Vector256.Sum(Avx.ConvertToVector256Single(a2));
        float s3 = Vector256.Sum(Avx.ConvertToVector256Single(a3));
        float s4 = Vector256.Sum(Avx.ConvertToVector256Single(a4));
        float s5 = Vector256.Sum(Avx.ConvertToVector256Single(a5));
        float s6 = Vector256.Sum(Avx.ConvertToVector256Single(a6));
        float s7 = Vector256.Sum(Avx.ConvertToVector256Single(a7));

        if (vectorLimit < cols)
        {
            AddEightTail(ref r0, ref qInRef, vectorLimit, cols, ref s0, ref s1, ref s2, ref s3, ref s4, ref s5, ref s6, ref s7);
        }

        output[row] = (s0 * rowScales[row] * inputScale) + bias[row];
        output[row + 1] = (s1 * rowScales[row + 1] * inputScale) + bias[row + 1];
        output[row + 2] = (s2 * rowScales[row + 2] * inputScale) + bias[row + 2];
        output[row + 3] = (s3 * rowScales[row + 3] * inputScale) + bias[row + 3];
        output[row + 4] = (s4 * rowScales[row + 4] * inputScale) + bias[row + 4];
        output[row + 5] = (s5 * rowScales[row + 5] * inputScale) + bias[row + 5];
        output[row + 6] = (s6 * rowScales[row + 6] * inputScale) + bias[row + 6];
        output[row + 7] = (s7 * rowScales[row + 7] * inputScale) + bias[row + 7];
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int MultiplyEightRowsChunked(
        ref short valuesRef,
        ref short qInRef,
        int rows,
        int cols,
        int vectorLimit,
        float[] rowScales,
        float inputScale,
        ReadOnlySpan<float> bias,
        Span<float> output)
    {
        int row = 0;
        for (; row + 7 < rows; row += 8)
        {
            for (int rowOffset = 0; rowOffset < 8; rowOffset++)
            {
                ref short rowRef = ref Unsafe.Add(ref valuesRef, (row + rowOffset) * cols);
                output[row + rowOffset] = (DotVpmadd(ref rowRef, ref qInRef, cols, vectorLimit) * rowScales[row + rowOffset] * inputScale) + bias[row + rowOffset];
            }
        }

        return row;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static float QuantizeInputAvx2(ReadOnlySpan<float> input, Span<short> output)
    {
        int len = input.Length;
        ref float inRef = ref MemoryMarshal.GetReference(input);
        Vector256<float> absMask = Vector256.Create(0x7FFFFFFF).AsSingle();
        Vector256<float> maxVec = Vector256<float>.Zero;
        int scanIndex = 0;
        int limit8 = len - (len % 8);

        for (; scanIndex < limit8; scanIndex += 8)
        {
            maxVec = Avx.Max(maxVec, Avx.And(Vector256.LoadUnsafe(ref inRef, (nuint)scanIndex), absMask));
        }

        float maxAbs = HorizontalMax(maxVec);
        for (; scanIndex < len; scanIndex++)
        {
            float abs = MathF.Abs(Unsafe.Add(ref inRef, scanIndex));
            if (float.IsNaN(abs))
            {
                return 0.0f;
            }

            if (abs > maxAbs)
            {
                maxAbs = abs;
            }
        }

        if (!float.IsFinite(maxAbs) || maxAbs < 1e-30f)
        {
            return 0.0f;
        }

        float invScale = InputQuantMax / maxAbs;
        var invVec = Vector256.Create(invScale);
        ref short outRef = ref MemoryMarshal.GetReference(output);
        int limit16 = len - (len % 16);
        int outputIndex = 0;

        for (; outputIndex < limit16; outputIndex += 16)
        {
            var loSrc = Vector256.LoadUnsafe(ref inRef, (nuint)outputIndex);
            var hiSrc = Vector256.LoadUnsafe(ref inRef, (nuint)(outputIndex + 8));
            Vector256<float> loClean = Avx.And(loSrc, Avx.CompareOrdered(loSrc, loSrc));
            Vector256<float> hiClean = Avx.And(hiSrc, Avx.CompareOrdered(hiSrc, hiSrc));
            Vector256<int> lo = Avx.ConvertToVector256Int32(Avx.Multiply(loClean, invVec));
            Vector256<int> hi = Avx.ConvertToVector256Int32(Avx.Multiply(hiClean, invVec));
            Vector256<short> packed = Avx2.Permute4x64(Avx2.PackSignedSaturate(lo, hi).AsInt64(), 0xD8).AsInt16();
            Vector256.StoreUnsafe(packed, ref outRef, (nuint)outputIndex);
        }

        for (; outputIndex < len; outputIndex++)
        {
            float value = Unsafe.Add(ref inRef, outputIndex);
            Unsafe.Add(ref outRef, outputIndex) = float.IsFinite(value)
                ? (short)MathF.Round(value * invScale)
                : (short)0;
        }

        return maxAbs / InputQuantMax;
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static float HorizontalMax(Vector256<float> lanes)
    {
        Vector128<float> max128 = Sse.Max(lanes.GetLower(), lanes.GetUpper());
        Vector128<float> shuf = Sse.MoveHighToLow(max128, max128);
        max128 = Sse.Max(max128, shuf);
        return MathF.Max(max128.GetElement(0), max128.GetElement(1));
    }

    private static void AddEightTail(
        ref short r0,
        ref short qInRef,
        int index,
        int cols,
        ref float s0,
        ref float s1,
        ref float s2,
        ref float s3,
        ref float s4,
        ref float s5,
        ref float s6,
        ref float s7)
    {
        for (; index < cols; index++)
        {
            int quantizedInput = Unsafe.Add(ref qInRef, index);
            s0 += Unsafe.Add(ref r0, index) * quantizedInput;
            s1 += Unsafe.Add(ref r0, cols + index) * quantizedInput;
            s2 += Unsafe.Add(ref r0, (2 * cols) + index) * quantizedInput;
            s3 += Unsafe.Add(ref r0, (3 * cols) + index) * quantizedInput;
            s4 += Unsafe.Add(ref r0, (4 * cols) + index) * quantizedInput;
            s5 += Unsafe.Add(ref r0, (5 * cols) + index) * quantizedInput;
            s6 += Unsafe.Add(ref r0, (6 * cols) + index) * quantizedInput;
            s7 += Unsafe.Add(ref r0, (7 * cols) + index) * quantizedInput;
        }
    }

    private static float DotVpmadd(ref short rowRef, ref short qInRef, int cols, int vectorLimit)
    {
        float sum = 0.0f;
        int index = 0;

        while (index < vectorLimit)
        {
            int chunkEnd = Math.Min(vectorLimit, index + SafeSinglePassColumns);
            Vector256<int> acc = Vector256<int>.Zero;
            for (; index < chunkEnd; index += Vector256<short>.Count)
            {
                nuint offset = (nuint)index;
                acc = Avx2.Add(acc, Avx2.MultiplyAddAdjacent(Vector256.LoadUnsafe(ref rowRef, offset), Vector256.LoadUnsafe(ref qInRef, offset)));
            }

            sum += Vector256.Sum(Avx.ConvertToVector256Single(acc));
        }

        for (; index < cols; index++)
        {
            sum += Unsafe.Add(ref rowRef, index) * Unsafe.Add(ref qInRef, index);
        }

        return sum;
    }
}
