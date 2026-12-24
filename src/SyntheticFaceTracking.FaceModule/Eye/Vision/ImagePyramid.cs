using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal sealed class ImagePyramid
{
    private readonly byte[] _level0 = new byte[FrameGeometry.PixelCount];
    private readonly byte[] _level1 = new byte[FrameGeometry.HalfPixelCount];
    private readonly byte[] _level2 = new byte[FrameGeometry.QuarterPixelCount];

    public Span<byte> Level0Writable => _level0;

    public ReadOnlySpan<byte> Level0 => _level0;

    public ReadOnlySpan<byte> Level1 => _level1;

    public ReadOnlySpan<byte> Level2 => _level2;

    public void Update(ReadOnlySpan<byte> frame)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(frame.Length, FrameGeometry.PixelCount, nameof(frame));
        frame.CopyTo(_level0);
        UpdateFromLevel0();
    }

    public void UpdateFromLevel0()
    {
        DownsampleBox2(_level0, FrameGeometry.Width, FrameGeometry.Height, _level1);
        DownsampleBox2(_level1, FrameGeometry.HalfWidth, FrameGeometry.HalfHeight, _level2);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DownsampleBox2(ReadOnlySpan<byte> source, int srcWidth, int srcHeight, Span<byte> destination)
    {
        int dstWidth = srcWidth >> 1;
        int dstHeight = srcHeight >> 1;
        ref byte srcRef = ref MemoryMarshal.GetReference(source);
        ref byte dstRef = ref MemoryMarshal.GetReference(destination);

        if (Avx2.IsSupported && srcWidth >= 64)
        {
            DownsampleBox2Avx2(ref srcRef, srcWidth, dstWidth, dstHeight, ref dstRef);
            return;
        }

        for (int pixelY = 0; pixelY < dstHeight; pixelY++)
        {
            int srcRow0 = (pixelY << 1) * srcWidth;
            int srcRow1 = srcRow0 + srcWidth;
            int dstRow = pixelY * dstWidth;

            for (int pixelX = 0; pixelX < dstWidth; pixelX++)
            {
                int sx = pixelX << 1;
                int sum = Unsafe.Add(ref srcRef, srcRow0 + sx)
                    + Unsafe.Add(ref srcRef, srcRow0 + sx + 1)
                    + Unsafe.Add(ref srcRef, srcRow1 + sx)
                    + Unsafe.Add(ref srcRef, srcRow1 + sx + 1)
                    + 2;
                Unsafe.Add(ref dstRef, dstRow + pixelX) = (byte)(sum >> 2);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void DownsampleBox2Avx2(ref byte srcRef, int srcWidth, int dstWidth, int dstHeight, ref byte dstRef)
    {
        Vector256<sbyte> ones8 = Vector256<sbyte>.One;
        Vector256<short> ones16 = Vector256<short>.One;

        for (int pixelY = 0; pixelY < dstHeight; pixelY++)
        {
            int srcRow0 = (pixelY << 1) * srcWidth;
            int srcRow1 = srcRow0 + srcWidth;
            int dstRow = pixelY * dstWidth;

            for (int pixelX = 0; pixelX < dstWidth; pixelX += 32)
            {
                int sx = pixelX << 1;
                Vector256<byte> v0 = Avx2.Average(
                    Vector256.LoadUnsafe(ref srcRef, (nuint)(srcRow0 + sx)),
                    Vector256.LoadUnsafe(ref srcRef, (nuint)(srcRow1 + sx)));
                Vector256<byte> v1 = Avx2.Average(
                    Vector256.LoadUnsafe(ref srcRef, (nuint)(srcRow0 + sx + 32)),
                    Vector256.LoadUnsafe(ref srcRef, (nuint)(srcRow1 + sx + 32)));

                Vector256<short> s0 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(v0, ones8), ones16), 1);
                Vector256<short> s1 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(v1, ones8), ones16), 1);
                Vector256<byte> packed = Avx2.Permute4x64(Avx2.PackUnsignedSaturate(s0, s1).AsUInt64(), 0b11_01_10_00).AsByte();
                Vector256.StoreUnsafe(packed, ref dstRef, (nuint)(dstRow + pixelX));
            }
        }
    }
}
