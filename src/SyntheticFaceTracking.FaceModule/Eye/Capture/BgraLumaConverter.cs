using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal static unsafe class BgraLumaConverter
{
    private static readonly float[] ByteToNormalized = BuildByteLookup();

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void Convert(byte* bgra, int rowPitch, Span<byte> destination)
    {
        ArgumentNullException.ThrowIfNull(bgra);
        ArgumentOutOfRangeException.ThrowIfLessThan(rowPitch, FrameGeometry.Width * 4, nameof(rowPitch));
        ArgumentOutOfRangeException.ThrowIfLessThan(destination.Length, FrameGeometry.PixelCount, nameof(destination));

        if (Avx2.IsSupported)
        {
            ConvertAvx2(bgra, rowPitch, destination);
            return;
        }

        ref byte dst = ref MemoryMarshal.GetReference(destination);
        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            byte* row = bgra + (pixelY * rowPitch);
            int dstRow = pixelY * FrameGeometry.Width;
            for (int pixelX = 0; pixelX < FrameGeometry.Width; pixelX++)
            {
                int offset = pixelX * 4;
                int blue = row[offset];
                int green = row[offset + 1];
                int red = row[offset + 2];
                Unsafe.Add(ref dst, dstRow + pixelX) = (byte)(((77 * red) + (150 * green) + (29 * blue) + 128) >> 8);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ConvertToLumaAndRgb(byte* bgra, int rowPitch, Span<byte> lumaDestination, Span<float> rgbDestination)
    {
        Convert(bgra, rowPitch, lumaDestination);
        if (rgbDestination.IsEmpty)
        {
            return;
        }

        ArgumentOutOfRangeException.ThrowIfLessThan(rgbDestination.Length, FrameGeometry.RgbFloatCount, nameof(rgbDestination));
        ref float lut = ref MemoryMarshal.GetArrayDataReference(ByteToNormalized);
        ref float dst = ref MemoryMarshal.GetReference(rgbDestination);

        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            byte* row = bgra + (pixelY * rowPitch);
            int dstRow = pixelY * FrameGeometry.Width * 3;
            for (int pixelX = 0; pixelX < FrameGeometry.Width; pixelX++)
            {
                int srcOff = pixelX * 4;
                int dstOff = dstRow + (pixelX * 3);
                Unsafe.Add(ref dst, dstOff) = Unsafe.Add(ref lut, row[srcOff + 2]);
                Unsafe.Add(ref dst, dstOff + 1) = Unsafe.Add(ref lut, row[srcOff + 1]);
                Unsafe.Add(ref dst, dstOff + 2) = Unsafe.Add(ref lut, row[srcOff]);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void ExpandLumaToRgb(ReadOnlySpan<byte> luma, Span<float> rgbDestination)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(luma.Length, FrameGeometry.PixelCount, nameof(luma));
        ArgumentOutOfRangeException.ThrowIfLessThan(rgbDestination.Length, FrameGeometry.RgbFloatCount, nameof(rgbDestination));

        ref float lut = ref MemoryMarshal.GetArrayDataReference(ByteToNormalized);
        ref byte src = ref MemoryMarshal.GetReference(luma);
        ref float dst = ref MemoryMarshal.GetReference(rgbDestination);
        for (int index = 0; index < FrameGeometry.PixelCount; index++)
        {
            float value = Unsafe.Add(ref lut, Unsafe.Add(ref src, index));
            int dstOff = index * 3;
            Unsafe.Add(ref dst, dstOff) = value;
            Unsafe.Add(ref dst, dstOff + 1) = value;
            Unsafe.Add(ref dst, dstOff + 2) = value;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void ConvertAvx2(byte* bgra, int rowPitch, Span<byte> destination)
    {
        Vector256<sbyte> weights = Vector256.Create(0x00264B0F).AsSByte();
        Vector256<short> ones16 = Vector256<short>.One;
        var round64 = Vector256.Create(64);
        var permute = Vector256.Create(0, 4, 1, 5, 2, 6, 3, 7);

        ref byte dst = ref MemoryMarshal.GetReference(destination);
        for (int pixelY = 0; pixelY < FrameGeometry.Height; pixelY++)
        {
            byte* row = bgra + (pixelY * rowPitch);
            int dstRow = pixelY * FrameGeometry.Width;
            for (int pixelX = 0; pixelX < FrameGeometry.Width; pixelX += 32)
            {
                byte* src = row + (pixelX * 4);
                Vector256<int> l0 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(src), weights), ones16), round64), 7);
                Vector256<int> l1 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(src + 32), weights), ones16), round64), 7);
                Vector256<int> l2 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(src + 64), weights), ones16), round64), 7);
                Vector256<int> l3 = Avx2.ShiftRightLogical(Avx2.Add(Avx2.MultiplyAddAdjacent(Avx2.MultiplyAddAdjacent(Avx.LoadVector256(src + 96), weights), ones16), round64), 7);

                Vector256<short> p01 = Avx2.PackSignedSaturate(l0, l1);
                Vector256<short> p23 = Avx2.PackSignedSaturate(l2, l3);
                Vector256<byte> packed = Avx2.PermuteVar8x32(Avx2.PackUnsignedSaturate(p01, p23).AsInt32(), permute).AsByte();
                Vector256.StoreUnsafe(packed, ref dst, (nuint)(dstRow + pixelX));
            }
        }
    }

    private static float[] BuildByteLookup()
    {
        float[] table = new float[256];
        for (int value = 0; value < 256; value++)
        {
            table[value] = (value / 127.5f) - 1.0f;
        }

        return table;
    }
}
