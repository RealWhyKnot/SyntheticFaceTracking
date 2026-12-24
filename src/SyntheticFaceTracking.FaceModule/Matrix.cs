using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class Matrix
{
    private readonly float[] _values;
    private readonly short[]? _int16Values;
    private readonly float[]? _rowScales;

    public Matrix(int rows, int columns, float[] values)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(values.Length, rows * columns, nameof(values));
        Rows = rows;
        Columns = columns;
        _values = values;
    }

    public Matrix(int rows, int columns, short[] int16Values, float[] rowScales)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(int16Values.Length, rows * columns, nameof(int16Values));
        ArgumentOutOfRangeException.ThrowIfNotEqual(rowScales.Length, rows, nameof(rowScales));
        Rows = rows;
        Columns = columns;
        _values = [];
        _int16Values = int16Values;
        _rowScales = rowScales;
    }

    public int Rows { get; }

    public int Columns { get; }

    public void Multiply(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(input.Length, Columns, nameof(input));
        ArgumentOutOfRangeException.ThrowIfNotEqual(bias.Length, Rows, nameof(bias));
        ArgumentOutOfRangeException.ThrowIfNotEqual(output.Length, Rows, nameof(output));

        if (_int16Values is not null && _rowScales is not null)
        {
            Int16MatrixKernel.Multiply(Rows, Columns, _int16Values, _rowScales, input, bias, output);
            return;
        }

        if (Fma.IsSupported && Columns >= Vector256<float>.Count)
        {
            MultiplyFma(input, bias, output);
            return;
        }

        for (int row = 0; row < Rows; row++)
        {
            output[row] = Dot(_values.AsSpan(row * Columns, Columns), input) + bias[row];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void MultiplyFma(ReadOnlySpan<float> input, ReadOnlySpan<float> bias, Span<float> output)
    {
        ref float inputRef = ref MemoryMarshal.GetReference(input);
        ref float valuesRef = ref MemoryMarshal.GetArrayDataReference(_values);
        int vectorLimit16 = Columns - (Columns % 16);
        int vectorLimit8 = Columns - (Columns % 8);
        int row = 0;

        for (; row + 3 < Rows; row += 4)
        {
            MultiplyFourRowsFma(ref valuesRef, ref inputRef, vectorLimit16, vectorLimit8, bias, output, row);
        }

        for (; row < Rows; row++)
        {
            ref float rowRef = ref Unsafe.Add(ref valuesRef, row * Columns);
            output[row] = DotFma(ref rowRef, ref inputRef, vectorLimit8) + bias[row];
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void MultiplyFourRowsFma(
        ref float valuesRef,
        ref float inputRef,
        int vectorLimit16,
        int vectorLimit8,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int row)
    {
        int stride = Columns;
        ref float r0 = ref Unsafe.Add(ref valuesRef, row * stride);
        ref float r1 = ref Unsafe.Add(ref r0, stride);
        ref float r2 = ref Unsafe.Add(ref r1, stride);
        ref float r3 = ref Unsafe.Add(ref r2, stride);
        Vector256<float> a0 = Vector256<float>.Zero;
        Vector256<float> b0 = Vector256<float>.Zero;
        Vector256<float> a1 = Vector256<float>.Zero;
        Vector256<float> b1 = Vector256<float>.Zero;
        Vector256<float> a2 = Vector256<float>.Zero;
        Vector256<float> b2 = Vector256<float>.Zero;
        Vector256<float> a3 = Vector256<float>.Zero;
        Vector256<float> b3 = Vector256<float>.Zero;

        int index = 0;
        for (; index < vectorLimit16; index += 16)
        {
            nuint o0 = (nuint)index;
            nuint o1 = o0 + 8;
            var x0 = Vector256.LoadUnsafe(ref inputRef, o0);
            var x1 = Vector256.LoadUnsafe(ref inputRef, o1);
            a0 = Fma.MultiplyAdd(x0, Vector256.LoadUnsafe(ref r0, o0), a0);
            b0 = Fma.MultiplyAdd(x1, Vector256.LoadUnsafe(ref r0, o1), b0);
            a1 = Fma.MultiplyAdd(x0, Vector256.LoadUnsafe(ref r1, o0), a1);
            b1 = Fma.MultiplyAdd(x1, Vector256.LoadUnsafe(ref r1, o1), b1);
            a2 = Fma.MultiplyAdd(x0, Vector256.LoadUnsafe(ref r2, o0), a2);
            b2 = Fma.MultiplyAdd(x1, Vector256.LoadUnsafe(ref r2, o1), b2);
            a3 = Fma.MultiplyAdd(x0, Vector256.LoadUnsafe(ref r3, o0), a3);
            b3 = Fma.MultiplyAdd(x1, Vector256.LoadUnsafe(ref r3, o1), b3);
        }

        if (index < vectorLimit8)
        {
            nuint offset = (nuint)index;
            var inputValue = Vector256.LoadUnsafe(ref inputRef, offset);
            a0 = Fma.MultiplyAdd(inputValue, Vector256.LoadUnsafe(ref r0, offset), a0);
            a1 = Fma.MultiplyAdd(inputValue, Vector256.LoadUnsafe(ref r1, offset), a1);
            a2 = Fma.MultiplyAdd(inputValue, Vector256.LoadUnsafe(ref r2, offset), a2);
            a3 = Fma.MultiplyAdd(inputValue, Vector256.LoadUnsafe(ref r3, offset), a3);
            index += 8;
        }

        FinishFourRowsFma(ref r0, ref inputRef, index, stride, bias, output, row, Avx.Add(a0, b0), Avx.Add(a1, b1), Avx.Add(a2, b2), Avx.Add(a3, b3));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void FinishFourRowsFma(
        ref float r0,
        ref float inputRef,
        int index,
        int stride,
        ReadOnlySpan<float> bias,
        Span<float> output,
        int row,
        Vector256<float> v0,
        Vector256<float> v1,
        Vector256<float> v2,
        Vector256<float> v3)
    {
        float s0 = Vector256.Sum(v0) + bias[row];
        float s1 = Vector256.Sum(v1) + bias[row + 1];
        float s2 = Vector256.Sum(v2) + bias[row + 2];
        float s3 = Vector256.Sum(v3) + bias[row + 3];

        for (; index < stride; index++)
        {
            float inputValue = Unsafe.Add(ref inputRef, index);
            s0 += Unsafe.Add(ref r0, index) * inputValue;
            s1 += Unsafe.Add(ref r0, stride + index) * inputValue;
            s2 += Unsafe.Add(ref r0, (2 * stride) + index) * inputValue;
            s3 += Unsafe.Add(ref r0, (3 * stride) + index) * inputValue;
        }

        output[row] = s0;
        output[row + 1] = s1;
        output[row + 2] = s2;
        output[row + 3] = s3;
    }

    private float DotFma(ref float rowRef, ref float inputRef, int vectorLimit)
    {
        Vector256<float> acc = Vector256<float>.Zero;
        int index = 0;
        for (; index < vectorLimit; index += Vector256<float>.Count)
        {
            nuint offset = (nuint)index;
            acc = Fma.MultiplyAdd(Vector256.LoadUnsafe(ref inputRef, offset), Vector256.LoadUnsafe(ref rowRef, offset), acc);
        }

        float sum = Vector256.Sum(acc);
        for (; index < Columns; index++)
        {
            sum += Unsafe.Add(ref rowRef, index) * Unsafe.Add(ref inputRef, index);
        }

        return sum;
    }

    private static float Dot(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        ReadOnlySpan<Vector<float>> leftBlocks = MemoryMarshal.Cast<float, Vector<float>>(left);
        ReadOnlySpan<Vector<float>> rightBlocks = MemoryMarshal.Cast<float, Vector<float>>(right);
        Vector<float> total = Vector<float>.Zero;
        for (int index = 0; index < leftBlocks.Length; index++)
        {
            total += leftBlocks[index] * rightBlocks[index];
        }

        float sum = Vector.Sum(total);
        for (int index = leftBlocks.Length * Vector<float>.Count; index < left.Length; index++)
        {
            sum += left[index] * right[index];
        }

        return sum;
    }
}
