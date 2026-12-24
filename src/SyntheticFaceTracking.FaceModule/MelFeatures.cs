using System.Numerics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class MelFeatures
{
    public const int BlockSamples = 320;
    public const int Bands = 40;
    public const int Count = Bands * 2;
    private const int Window = 400;
    private const int Hop = BlockSamples / 2;
    private const int FftSize = 512;
    private const int HalfFft = FftSize / 2;
    private const int Bins = HalfFft + 1;
    private const int SampleRate = 16_000;
    private const double LowHz = 60.0;
    private const double HighHz = 7200.0;
    private const float LogFloor = 1e-5f;

    private static readonly float[] Hann = [.. Enumerable.Range(0, Window).Select(index => (float)(0.5 - (0.5 * Math.Cos(2.0 * Math.PI * index / Window))))];
    private static readonly int[] BitReversed = BuildBitReversal(HalfFft);
    private static readonly float[] TwiddleCos = [.. Enumerable.Range(0, HalfFft).Select(index => (float)Math.Cos(-2.0 * Math.PI * index / FftSize))];
    private static readonly float[] TwiddleSin = [.. Enumerable.Range(0, HalfFft).Select(index => (float)Math.Sin(-2.0 * Math.PI * index / FftSize))];
    private static readonly float[] StageCos = BuildStageTwiddles(TwiddleCos);
    private static readonly float[] StageSin = BuildStageTwiddles(TwiddleSin);
    private static readonly int[] BandStarts = new int[Bands];
    private static readonly int[] BandOffsets = new int[Bands + 1];
    private static readonly float[] BandWeights = BuildSparseFilters();

    private readonly float[] _history = new float[Window - Hop + BlockSamples];
    private readonly float[] _real = new float[HalfFft];
    private readonly float[] _imag = new float[HalfFft];
    private readonly float[] _power = new float[Bins];

    public void Reset() => Array.Clear(_history);

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Compute(ReadOnlySpan<float> block, Span<float> features)
    {
        ArgumentOutOfRangeException.ThrowIfNotEqual(block.Length, BlockSamples, nameof(block));
        Array.Copy(_history, BlockSamples, _history, 0, _history.Length - BlockSamples);
        block.CopyTo(_history.AsSpan(_history.Length - BlockSamples));
        for (int column = 0; column < 2; column++)
        {
            ComputeColumn(_history.AsSpan(column * Hop, Window), features.Slice(column * Bands, Bands));
        }
    }

    private static float[] BuildStageTwiddles(float[] source)
    {
        float[] packed = new float[HalfFft];
        for (int size = 2; size <= HalfFft; size <<= 1)
        {
            int half = size >> 1;
            int stride = FftSize / size;
            for (int offset = 0; offset < half; offset++)
            {
                packed[half + offset] = source[offset * stride];
            }
        }

        return packed;
    }

    private static float[] BuildSparseFilters()
    {
        double low = HzToMel(LowHz);
        double high = HzToMel(HighHz);
        double[] points = [.. Enumerable.Range(0, Bands + 2).Select(step => MelToHz(low + ((high - low) * step / (Bands + 1))))];
        var weights = new List<float>(512);
        for (int band = 0; band < Bands; band++)
        {
            BandOffsets[band] = weights.Count;
            int firstBin = -1;
            for (int bin = 0; bin < Bins; bin++)
            {
                double hz = bin * (double)SampleRate / FftSize;
                double rising = (hz - points[band]) / (points[band + 1] - points[band]);
                double falling = (points[band + 2] - hz) / (points[band + 2] - points[band + 1]);
                float weight = (float)Math.Max(0.0, Math.Min(rising, falling));
                if (weight > 0.0f)
                {
                    if (firstBin < 0)
                    {
                        firstBin = bin;
                    }

                    weights.Add(weight);
                }
            }

            BandStarts[band] = Math.Max(0, firstBin);
        }

        BandOffsets[Bands] = weights.Count;
        return [.. weights];
    }

    private static double HzToMel(double hz) => 2595.0 * Math.Log10(1.0 + (hz / 700.0));

    private static double MelToHz(double mel) => 700.0 * (Math.Pow(10.0, mel / 2595.0) - 1.0);

    private static int[] BuildBitReversal(int length)
    {
        int bits = BitOperations.Log2((uint)length);
        int[] order = new int[length];
        for (int index = 0; index < length; index++)
        {
            for (int bit = 0; bit < bits; bit++)
            {
                order[index] |= ((index >> bit) & 1) << (bits - 1 - bit);
            }
        }

        return order;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ComputeColumn(ReadOnlySpan<float> samples, Span<float> mel)
    {
        PackRealFftInput(samples);
        RunComplexFft();
        UnpackRealPower();
        ApplyMelFilters(mel);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PackRealFftInput(ReadOnlySpan<float> samples)
    {
        ref float sampRef = ref MemoryMarshal.GetReference(samples);
        ref float hannRef = ref MemoryMarshal.GetArrayDataReference(Hann);
        ref int revRef = ref MemoryMarshal.GetArrayDataReference(BitReversed);
        ref float realRef = ref MemoryMarshal.GetArrayDataReference(_real);
        ref float imagRef = ref MemoryMarshal.GetArrayDataReference(_imag);

        for (int index = 0; index < HalfFft; index++)
        {
            int evenSample = Unsafe.Add(ref revRef, index) << 1;
            int oddSample = evenSample + 1;
            Unsafe.Add(ref realRef, index) = evenSample < Window ? Unsafe.Add(ref sampRef, evenSample) * Unsafe.Add(ref hannRef, evenSample) : 0.0f;
            Unsafe.Add(ref imagRef, index) = oddSample < Window ? Unsafe.Add(ref sampRef, oddSample) * Unsafe.Add(ref hannRef, oddSample) : 0.0f;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void RunComplexFft()
    {
        ref float realRef = ref MemoryMarshal.GetArrayDataReference(_real);
        ref float imagRef = ref MemoryMarshal.GetArrayDataReference(_imag);
        ref float cosRef = ref MemoryMarshal.GetArrayDataReference(StageCos);
        ref float sinRef = ref MemoryMarshal.GetArrayDataReference(StageSin);
        bool useFma = Fma.IsSupported && Avx2.IsSupported;

        for (int size = 2; size <= HalfFft; size <<= 1)
        {
            int half = size >> 1;
            if (useFma && half >= Vector256<float>.Count)
            {
                RunFftStageAvx2(ref realRef, ref imagRef, ref cosRef, ref sinRef, size, half);
            }
            else
            {
                RunFftStageScalar(ref realRef, ref imagRef, ref cosRef, ref sinRef, size, half);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunFftStageAvx2(
        ref float realRef,
        ref float imagRef,
        ref float cosRef,
        ref float sinRef,
        int size,
        int half)
    {
        ref float stageCos = ref Unsafe.Add(ref cosRef, half);
        ref float stageSin = ref Unsafe.Add(ref sinRef, half);

        for (int start = 0; start < HalfFft; start += size)
        {
            for (int offset = 0; offset < half; offset += Vector256<float>.Count)
            {
                nuint evenOff = (nuint)(start + offset);
                nuint oddOff = evenOff + (nuint)half;
                nuint twOff = (nuint)offset;

                var wr = Vector256.LoadUnsafe(ref stageCos, twOff);
                var wi = Vector256.LoadUnsafe(ref stageSin, twOff);
                var oddR = Vector256.LoadUnsafe(ref realRef, oddOff);
                var oddI = Vector256.LoadUnsafe(ref imagRef, oddOff);

                Vector256<float> tr = Fma.MultiplySubtract(oddR, wr, Avx.Multiply(oddI, wi));
                Vector256<float> ti = Fma.MultiplyAdd(oddR, wi, Avx.Multiply(oddI, wr));

                var er = Vector256.LoadUnsafe(ref realRef, evenOff);
                var ei = Vector256.LoadUnsafe(ref imagRef, evenOff);

                Vector256.StoreUnsafe(Avx.Add(er, tr), ref realRef, evenOff);
                Vector256.StoreUnsafe(Avx.Add(ei, ti), ref imagRef, evenOff);
                Vector256.StoreUnsafe(Avx.Subtract(er, tr), ref realRef, oddOff);
                Vector256.StoreUnsafe(Avx.Subtract(ei, ti), ref imagRef, oddOff);
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static void RunFftStageScalar(
        ref float realRef,
        ref float imagRef,
        ref float cosRef,
        ref float sinRef,
        int size,
        int half)
    {
        for (int start = 0; start < HalfFft; start += size)
        {
            for (int offset = 0; offset < half; offset++)
            {
                int evenIndex = start + offset;
                int oddIndex = evenIndex + half;
                float wr = Unsafe.Add(ref cosRef, half + offset);
                float wi = Unsafe.Add(ref sinRef, half + offset);
                float oddR = Unsafe.Add(ref realRef, oddIndex);
                float oddI = Unsafe.Add(ref imagRef, oddIndex);
                float tr = (oddR * wr) - (oddI * wi);
                float ti = (oddR * wi) + (oddI * wr);
                float er = Unsafe.Add(ref realRef, evenIndex);
                float ei = Unsafe.Add(ref imagRef, evenIndex);
                Unsafe.Add(ref realRef, evenIndex) = er + tr;
                Unsafe.Add(ref imagRef, evenIndex) = ei + ti;
                Unsafe.Add(ref realRef, oddIndex) = er - tr;
                Unsafe.Add(ref imagRef, oddIndex) = ei - ti;
            }
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void UnpackRealPower()
    {
        ref float realRef = ref MemoryMarshal.GetArrayDataReference(_real);
        ref float imagRef = ref MemoryMarshal.GetArrayDataReference(_imag);
        ref float powRef = ref MemoryMarshal.GetArrayDataReference(_power);
        ref float cosRef = ref MemoryMarshal.GetArrayDataReference(TwiddleCos);
        ref float sinRef = ref MemoryMarshal.GetArrayDataReference(TwiddleSin);

        float dc = realRef + imagRef;
        float nyquist = realRef - imagRef;
        powRef = dc * dc;
        Unsafe.Add(ref powRef, HalfFft) = nyquist * nyquist;

        int quarter = HalfFft >> 1;
        float qr = Unsafe.Add(ref realRef, quarter);
        float qi = Unsafe.Add(ref imagRef, quarter);
        Unsafe.Add(ref powRef, quarter) = (qr * qr) + (qi * qi);

        int frequencyBin = 1;
        if (Fma.IsSupported && Avx2.IsSupported)
        {
            frequencyBin = UnpackRealPowerAvx2(ref realRef, ref imagRef, ref powRef, ref cosRef, ref sinRef, quarter);
        }

        for (; frequencyBin < quarter; frequencyBin++)
        {
            int mirror = HalfFft - frequencyBin;
            float r1 = Unsafe.Add(ref realRef, frequencyBin);
            float i1 = Unsafe.Add(ref imagRef, frequencyBin);
            float r2 = Unsafe.Add(ref realRef, mirror);
            float i2 = Unsafe.Add(ref imagRef, mirror);

            float er = 0.5f * (r1 + r2);
            float ei = 0.5f * (i1 - i2);
            float orVal = 0.5f * (i1 + i2);
            float oiVal = -0.5f * (r1 - r2);

            float wr = Unsafe.Add(ref cosRef, frequencyBin);
            float wi = Unsafe.Add(ref sinRef, frequencyBin);
            float tr = (orVal * wr) - (oiVal * wi);
            float ti = (orVal * wi) + (oiVal * wr);

            float xr = er + tr;
            float xi = ei + ti;
            Unsafe.Add(ref powRef, frequencyBin) = (xr * xr) + (xi * xi);

            float mr = er - tr;
            float mi = -(ei - ti);
            Unsafe.Add(ref powRef, mirror) = (mr * mr) + (mi * mi);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private static int UnpackRealPowerAvx2(
        ref float realRef,
        ref float imagRef,
        ref float powRef,
        ref float cosRef,
        ref float sinRef,
        int quarter)
    {
        var halfVec = Vector256.Create(0.5f);
        var negHalf = Vector256.Create(-0.5f);
        var reverse = Vector256.Create(7, 6, 5, 4, 3, 2, 1, 0);
        int frequencyBin = 1;

        for (; frequencyBin + 7 < quarter; frequencyBin += 8)
        {
            nuint kOff = (nuint)frequencyBin;
            nuint mirBase = (nuint)(HalfFft - frequencyBin - 7);
            var r1 = Vector256.LoadUnsafe(ref realRef, kOff);
            var i1 = Vector256.LoadUnsafe(ref imagRef, kOff);
            Vector256<float> r2 = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref realRef, mirBase), reverse);
            Vector256<float> i2 = Avx2.PermuteVar8x32(Vector256.LoadUnsafe(ref imagRef, mirBase), reverse);

            Vector256<float> er = Avx.Multiply(halfVec, Avx.Add(r1, r2));
            Vector256<float> ei = Avx.Multiply(halfVec, Avx.Subtract(i1, i2));
            Vector256<float> orVal = Avx.Multiply(halfVec, Avx.Add(i1, i2));
            Vector256<float> oiVal = Avx.Multiply(negHalf, Avx.Subtract(r1, r2));

            var wr = Vector256.LoadUnsafe(ref cosRef, kOff);
            var wi = Vector256.LoadUnsafe(ref sinRef, kOff);
            Vector256<float> tr = Fma.MultiplySubtract(orVal, wr, Avx.Multiply(oiVal, wi));
            Vector256<float> ti = Fma.MultiplyAdd(orVal, wi, Avx.Multiply(oiVal, wr));

            Vector256<float> xr = Avx.Add(er, tr);
            Vector256<float> xi = Avx.Add(ei, ti);
            Vector256.StoreUnsafe(Fma.MultiplyAdd(xr, xr, Avx.Multiply(xi, xi)), ref powRef, kOff);

            Vector256<float> mr = Avx.Subtract(er, tr);
            Vector256<float> mi = Avx.Subtract(ei, ti);
            Vector256<float> mirPow = Avx2.PermuteVar8x32(Fma.MultiplyAdd(mr, mr, Avx.Multiply(mi, mi)), reverse);
            Vector256.StoreUnsafe(mirPow, ref powRef, mirBase);
        }

        return frequencyBin;
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void ApplyMelFilters(Span<float> mel)
    {
        ref float powRef = ref MemoryMarshal.GetArrayDataReference(_power);
        ref float wRef = ref MemoryMarshal.GetArrayDataReference(BandWeights);
        ref int startRef = ref MemoryMarshal.GetArrayDataReference(BandStarts);
        ref int offRef = ref MemoryMarshal.GetArrayDataReference(BandOffsets);

        for (int band = 0; band < Bands; band++)
        {
            int bin = Unsafe.Add(ref startRef, band);
            int offset = Unsafe.Add(ref offRef, band);
            int end = Unsafe.Add(ref offRef, band + 1);
            float sum = 0.0f;
            for (; offset < end; offset++, bin++)
            {
                sum += Unsafe.Add(ref powRef, bin) * Unsafe.Add(ref wRef, offset);
            }

            mel[band] = MathF.Log(sum + LogFloor);
        }
    }
}
