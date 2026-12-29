using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal static class RoiSadKernel
{
    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static float MeasureCentralTexture(ReadOnlySpan<byte> frame)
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
    public static long ComputeRoiSad(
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
}
