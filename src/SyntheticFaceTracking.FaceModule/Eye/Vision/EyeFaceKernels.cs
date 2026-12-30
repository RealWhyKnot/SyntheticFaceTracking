using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal static class EyeFaceKernels
{
    private const float InvSix = 1.0f / 6.0f;

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RunConv3x3(
        float[] input,
        int inH,
        int inW,
        int inC,
        float[] output,
        int outH,
        int outW,
        int outC,
        int stride,
        int dilation,
        float[] weights,
        float[] bias,
        bool hardSwish)
    {
        if (Fma.IsSupported && Avx2.IsSupported && (outC & 7) == 0)
        {
            RunConv3x3Avx(input, inH, inW, inC, output, outH, outW, outC, stride, dilation, weights, bias, hardSwish);
            return;
        }

        RunConv3x3Scalar(input, inH, inW, inC, output, outH, outW, outC, stride, dilation, weights, bias, hardSwish);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RunDepthwise3x3(
        float[] input,
        int inH,
        int inW,
        int channels,
        float[] output,
        int outH,
        int outW,
        int stride,
        int dilation,
        float[] weights,
        float[] bias)
    {
        if (Fma.IsSupported && Avx2.IsSupported && (channels & 7) == 0)
        {
            RunDepthwise3x3Avx(input, inH, inW, channels, output, outH, outW, stride, dilation, weights, bias);
            return;
        }

        RunDepthwise3x3Scalar(input, inH, inW, channels, output, outH, outW, stride, dilation, weights, bias);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RunPointwise1x1(
        float[] input,
        int pixels,
        int inC,
        float[] output,
        int outC,
        float[] weights,
        float[] bias,
        float[]? residual,
        bool hardSwish)
    {
        if (Fma.IsSupported && Avx2.IsSupported && (outC & 7) == 0)
        {
            RunPointwise1x1Avx(input, pixels, inC, output, outC, weights, bias, residual, hardSwish);
            return;
        }

        RunPointwise1x1Scalar(input, pixels, inC, output, outC, weights, bias, residual, hardSwish);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public static void RunUpsampleAddActivate(
        float[] lowRes,
        int lowH,
        int lowW,
        int channels,
        float[] skip,
        float[] output,
        bool hardSwish)
    {
        int highW = lowW * 2;
        ref float loRef = ref MemoryMarshal.GetArrayDataReference(lowRes);
        ref float skRef = ref MemoryMarshal.GetArrayDataReference(skip);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        bool useAvx = Avx2.IsSupported && (channels & 7) == 0;

        for (int hy = 0; hy < lowH * 2; hy++)
        {
            int ly = hy >> 1;
            for (int hx = 0; hx < highW; hx++)
            {
                int lx = hx >> 1;
                int loBase = ((ly * lowW) + lx) * channels;
                int hiBase = ((hy * highW) + hx) * channels;

                if (useAvx)
                {
                    for (int ch = 0; ch < channels; ch += 8)
                    {
                        Vector256<float> sum = Avx.Add(
                            Vector256.LoadUnsafe(ref loRef, (nuint)(loBase + ch)),
                            Vector256.LoadUnsafe(ref skRef, (nuint)(hiBase + ch)));
                        Vector256.StoreUnsafe(sum, ref outRef, (nuint)(hiBase + ch));
                    }

                    if (hardSwish)
                    {
                        ApplyHardSwishAvx(ref outRef, hiBase, channels);
                    }
                }
                else
                {
                    for (int ch = 0; ch < channels; ch++)
                    {
                        Unsafe.Add(ref outRef, hiBase + ch) = Unsafe.Add(ref loRef, loBase + ch) + Unsafe.Add(ref skRef, hiBase + ch);
                    }

                    if (hardSwish)
                    {
                        ApplyHardSwishScalar(ref outRef, hiBase, channels);
                    }
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunConv3x3Avx(
        float[] input,
        int inH,
        int inW,
        int inC,
        float[] output,
        int outH,
        int outW,
        int outC,
        int stride,
        int dilation,
        float[] weights,
        float[] bias,
        bool hardSwish)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);
        int wStrideK = inC * outC;

        for (int oy = 0; oy < outH; oy++)
        {
            int baseY = (oy * stride) - dilation;
            for (int ox = 0; ox < outW; ox++)
            {
                int baseX = (ox * stride) - dilation;
                int dstBase = ((oy * outW) + ox) * outC;
                CopyBiasAvx(ref bRef, ref outRef, dstBase, outC);

                for (int ky = 0; ky < 3; ky++)
                {
                    int inY = baseY + (ky * dilation);
                    if ((uint)inY >= (uint)inH)
                    {
                        continue;
                    }

                    for (int kx = 0; kx < 3; kx++)
                    {
                        int inX = baseX + (kx * dilation);
                        if ((uint)inX >= (uint)inW)
                        {
                            continue;
                        }

                        int srcBase = ((inY * inW) + inX) * inC;
                        int wBaseK = ((ky * 3) + kx) * wStrideK;
                        AccumulateBroadcastAvx(ref inRef, srcBase, inC, ref wRef, wBaseK, ref outRef, dstBase, outC);
                    }
                }

                if (hardSwish)
                {
                    ApplyHardSwishAvx(ref outRef, dstBase, outC);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunConv3x3Scalar(
        float[] input,
        int inH,
        int inW,
        int inC,
        float[] output,
        int outH,
        int outW,
        int outC,
        int stride,
        int dilation,
        float[] weights,
        float[] bias,
        bool hardSwish)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);
        int wStrideK = inC * outC;

        for (int oy = 0; oy < outH; oy++)
        {
            int baseY = (oy * stride) - dilation;
            for (int ox = 0; ox < outW; ox++)
            {
                int baseX = (ox * stride) - dilation;
                int dstBase = ((oy * outW) + ox) * outC;
                for (int oc = 0; oc < outC; oc++)
                {
                    Unsafe.Add(ref outRef, dstBase + oc) = Unsafe.Add(ref bRef, oc);
                }

                for (int ky = 0; ky < 3; ky++)
                {
                    int inY = baseY + (ky * dilation);
                    if ((uint)inY >= (uint)inH)
                    {
                        continue;
                    }

                    for (int kx = 0; kx < 3; kx++)
                    {
                        int inX = baseX + (kx * dilation);
                        if ((uint)inX >= (uint)inW)
                        {
                            continue;
                        }

                        int srcBase = ((inY * inW) + inX) * inC;
                        int wBaseK = ((ky * 3) + kx) * wStrideK;
                        AccumulateBroadcastScalar(ref inRef, srcBase, inC, ref wRef, wBaseK, ref outRef, dstBase, outC);
                    }
                }

                if (hardSwish)
                {
                    ApplyHardSwishScalar(ref outRef, dstBase, outC);
                }
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunDepthwise3x3Avx(
        float[] input,
        int inH,
        int inW,
        int channels,
        float[] output,
        int outH,
        int outW,
        int stride,
        int dilation,
        float[] weights,
        float[] bias)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);

        for (int oy = 0; oy < outH; oy++)
        {
            int baseY = (oy * stride) - dilation;
            for (int ox = 0; ox < outW; ox++)
            {
                int baseX = (ox * stride) - dilation;
                int dstBase = ((oy * outW) + ox) * channels;
                CopyBiasAvx(ref bRef, ref outRef, dstBase, channels);

                for (int ky = 0; ky < 3; ky++)
                {
                    int inY = baseY + (ky * dilation);
                    if ((uint)inY >= (uint)inH)
                    {
                        continue;
                    }

                    for (int kx = 0; kx < 3; kx++)
                    {
                        int inX = baseX + (kx * dilation);
                        if ((uint)inX >= (uint)inW)
                        {
                            continue;
                        }

                        int srcBase = ((inY * inW) + inX) * channels;
                        int wBase = ((ky * 3) + kx) * channels;
                        for (int ch = 0; ch < channels; ch += 8)
                        {
                            nuint dOff = (nuint)(dstBase + ch);
                            var acc = Vector256.LoadUnsafe(ref outRef, dOff);
                            var xVec = Vector256.LoadUnsafe(ref inRef, (nuint)(srcBase + ch));
                            var wVec = Vector256.LoadUnsafe(ref wRef, (nuint)(wBase + ch));
                            Vector256.StoreUnsafe(Fma.MultiplyAdd(xVec, wVec, acc), ref outRef, dOff);
                        }
                    }
                }

                ApplyHardSwishAvx(ref outRef, dstBase, channels);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunDepthwise3x3Scalar(
        float[] input,
        int inH,
        int inW,
        int channels,
        float[] output,
        int outH,
        int outW,
        int stride,
        int dilation,
        float[] weights,
        float[] bias)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);

        for (int oy = 0; oy < outH; oy++)
        {
            int baseY = (oy * stride) - dilation;
            for (int ox = 0; ox < outW; ox++)
            {
                int baseX = (ox * stride) - dilation;
                int dstBase = ((oy * outW) + ox) * channels;
                for (int ch = 0; ch < channels; ch++)
                {
                    Unsafe.Add(ref outRef, dstBase + ch) = Unsafe.Add(ref bRef, ch);
                }

                for (int ky = 0; ky < 3; ky++)
                {
                    int inY = baseY + (ky * dilation);
                    if ((uint)inY >= (uint)inH)
                    {
                        continue;
                    }

                    for (int kx = 0; kx < 3; kx++)
                    {
                        int inX = baseX + (kx * dilation);
                        if ((uint)inX >= (uint)inW)
                        {
                            continue;
                        }

                        int srcBase = ((inY * inW) + inX) * channels;
                        int wBase = ((ky * 3) + kx) * channels;
                        for (int ch = 0; ch < channels; ch++)
                        {
                            Unsafe.Add(ref outRef, dstBase + ch) += Unsafe.Add(ref inRef, srcBase + ch) * Unsafe.Add(ref wRef, wBase + ch);
                        }
                    }
                }

                ApplyHardSwishScalar(ref outRef, dstBase, channels);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunPointwise1x1Avx(
        float[] input,
        int pixels,
        int inC,
        float[] output,
        int outC,
        float[] weights,
        float[] bias,
        float[]? residual,
        bool hardSwish)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);
        bool hasRes = residual is not null;
        ref float resRef = ref (hasRes ? ref MemoryMarshal.GetArrayDataReference(residual!) : ref inRef);

        for (int pixel = 0; pixel < pixels; pixel++)
        {
            int srcBase = pixel * inC;
            int dstBase = pixel * outC;
            if (hasRes)
            {
                for (int oc = 0; oc < outC; oc += 8)
                {
                    Vector256<float> init = Avx.Add(
                        Vector256.LoadUnsafe(ref bRef, (nuint)oc),
                        Vector256.LoadUnsafe(ref resRef, (nuint)(dstBase + oc)));
                    Vector256.StoreUnsafe(init, ref outRef, (nuint)(dstBase + oc));
                }
            }
            else
            {
                CopyBiasAvx(ref bRef, ref outRef, dstBase, outC);
            }

            AccumulateBroadcastAvx(ref inRef, srcBase, inC, ref wRef, 0, ref outRef, dstBase, outC);
            if (hardSwish)
            {
                ApplyHardSwishAvx(ref outRef, dstBase, outC);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunPointwise1x1Scalar(
        float[] input,
        int pixels,
        int inC,
        float[] output,
        int outC,
        float[] weights,
        float[] bias,
        float[]? residual,
        bool hardSwish)
    {
        ref float inRef = ref MemoryMarshal.GetArrayDataReference(input);
        ref float outRef = ref MemoryMarshal.GetArrayDataReference(output);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(weights);
        ref float bRef = ref MemoryMarshal.GetArrayDataReference(bias);
        bool hasRes = residual is not null;
        ref float resRef = ref (hasRes ? ref MemoryMarshal.GetArrayDataReference(residual!) : ref inRef);

        for (int pixel = 0; pixel < pixels; pixel++)
        {
            int srcBase = pixel * inC;
            int dstBase = pixel * outC;
            for (int oc = 0; oc < outC; oc++)
            {
                float init = Unsafe.Add(ref bRef, oc);
                if (hasRes)
                {
                    init += Unsafe.Add(ref resRef, dstBase + oc);
                }

                Unsafe.Add(ref outRef, dstBase + oc) = init;
            }

            AccumulateBroadcastScalar(ref inRef, srcBase, inC, ref wRef, 0, ref outRef, dstBase, outC);
            if (hardSwish)
            {
                ApplyHardSwishScalar(ref outRef, dstBase, outC);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void CopyBiasAvx(ref float bRef, ref float outRef, int dstBase, int outC)
    {
        for (int oc = 0; oc < outC; oc += 8)
        {
            Vector256.StoreUnsafe(Vector256.LoadUnsafe(ref bRef, (nuint)oc), ref outRef, (nuint)(dstBase + oc));
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateBroadcastAvx(
        ref float inRef,
        int srcBase,
        int inC,
        ref float wRef,
        int wBase,
        ref float outRef,
        int dstBase,
        int outC)
    {
        for (int ic = 0; ic < inC; ic++)
        {
            var xVec = Vector256.Create(Unsafe.Add(ref inRef, srcBase + ic));
            int wOff = wBase + (ic * outC);
            for (int oc = 0; oc < outC; oc += 8)
            {
                nuint dOff = (nuint)(dstBase + oc);
                var acc = Vector256.LoadUnsafe(ref outRef, dOff);
                var wVec = Vector256.LoadUnsafe(ref wRef, (nuint)(wOff + oc));
                Vector256.StoreUnsafe(Fma.MultiplyAdd(xVec, wVec, acc), ref outRef, dOff);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void AccumulateBroadcastScalar(
        ref float inRef,
        int srcBase,
        int inC,
        ref float wRef,
        int wBase,
        ref float outRef,
        int dstBase,
        int outC)
    {
        for (int ic = 0; ic < inC; ic++)
        {
            float xVal = Unsafe.Add(ref inRef, srcBase + ic);
            int wOff = wBase + (ic * outC);
            for (int oc = 0; oc < outC; oc++)
            {
                Unsafe.Add(ref outRef, dstBase + oc) += xVal * Unsafe.Add(ref wRef, wOff + oc);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyHardSwishAvx(ref float dataRef, int baseOffset, int count)
    {
        Vector256<float> zero = Vector256<float>.Zero;
        var three = Vector256.Create(3.0f);
        var six = Vector256.Create(6.0f);
        var invSix = Vector256.Create(InvSix);
        for (int index = 0; index < count; index += 8)
        {
            nuint off = (nuint)(baseOffset + index);
            var value = Vector256.LoadUnsafe(ref dataRef, off);
            Vector256<float> gate = Avx.Min(six, Avx.Max(zero, Avx.Add(value, three)));
            Vector256.StoreUnsafe(Avx.Multiply(Avx.Multiply(value, gate), invSix), ref dataRef, off);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void ApplyHardSwishScalar(ref float dataRef, int baseOffset, int count)
    {
        for (int index = 0; index < count; index++)
        {
            float value = Unsafe.Add(ref dataRef, baseOffset + index);
            Unsafe.Add(ref dataRef, baseOffset + index) = value * Math.Clamp(value + 3.0f, 0.0f, 6.0f) * InvSix;
        }
    }
}
