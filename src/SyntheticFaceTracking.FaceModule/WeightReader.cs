using System.Runtime.InteropServices;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class WeightReader
{
    private readonly Stream _stream;

    public WeightReader(Stream stream)
    {
        _stream = stream;
    }

    public float[] Read(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        float[] values = new float[count];
        _stream.ReadExactly(MemoryMarshal.AsBytes(values.AsSpan()));
        return Array.TrueForAll(values, float.IsFinite)
            ? values
            : throw new InvalidDataException("the model holds numbers that are not finite");
    }

    public float[] ReadHalf(int count)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(count);
        var packed = new Half[count];
        _stream.ReadExactly(MemoryMarshal.AsBytes(packed.AsSpan()));
        float[] values = new float[count];
        for (int index = 0; index < count; index++)
        {
            float value = (float)packed[index];
            if (!float.IsFinite(value))
            {
                throw new InvalidDataException("the model holds numbers that are not finite");
            }

            values[index] = value;
        }

        return values;
    }

    public Matrix ReadMatrix(int rows, int columns, int weightBytes)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(rows);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(columns);
        int count = checked(rows * columns);
        if (weightBytes == 2 && Avx2.IsSupported && Fma.IsSupported)
        {
            return ReadInt16Matrix(rows, columns, count);
        }

        float[] values = weightBytes == 2 ? ReadHalf(count) : Read(count);
        return new Matrix(rows, columns, values);
    }

    private Matrix ReadInt16Matrix(int rows, int columns, int count)
    {
        short[] packed = new short[count];
        float[] rowScales = new float[rows];
        var rowHalf = new Half[columns];
        float[] rowFloat = new float[columns];

        for (int row = 0; row < rows; row++)
        {
            _stream.ReadExactly(MemoryMarshal.AsBytes(rowHalf.AsSpan()));
            float maxAbs = 0.0f;
            for (int col = 0; col < columns; col++)
            {
                float value = (float)rowHalf[col];
                if (!float.IsFinite(value))
                {
                    throw new InvalidDataException("the model holds numbers that are not finite");
                }

                rowFloat[col] = value;
                float abs = MathF.Abs(value);
                if (abs > maxAbs)
                {
                    maxAbs = abs;
                }
            }

            if (maxAbs < 1e-30f)
            {
                continue;
            }

            float invScale = Int16MatrixKernel.WeightQuantMax / maxAbs;
            rowScales[row] = maxAbs / Int16MatrixKernel.WeightQuantMax;
            int offset = row * columns;
            for (int col = 0; col < columns; col++)
            {
                packed[offset + col] = (short)MathF.Round(rowFloat[col] * invScale);
            }
        }

        return new Matrix(rows, columns, packed, rowScales);
    }

    public void ExpectEnd()
    {
        if (_stream.ReadByte() >= 0)
        {
            throw new InvalidDataException("the model file is longer than its header says");
        }
    }
}
