using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceNetwork
{
    private readonly MelFeatures _mel = new();
    private readonly float[] _rawMel = new float[MelFeatures.Count];
    private readonly MemberRunner[] _runners;
    private readonly float[]? _scratch;

    public FaceNetwork(FaceModel model)
        : this(model.Members)
    {
    }

    public FaceNetwork(IReadOnlyList<FaceModelMember> members)
    {
        ArgumentOutOfRangeException.ThrowIfZero(members.Count, nameof(members));
        Outputs = members[0].Header.Outputs;
        _runners = [.. members.Select(member => new MemberRunner(member))];
        if (_runners.Length > 1)
        {
            _scratch = new float[Outputs];
        }
    }

    public int Outputs { get; }

    public void Reset()
    {
        _mel.Reset();
        foreach (MemberRunner runner in _runners)
        {
            runner.Reset();
        }
    }

    public void DecayHiddenState(float factor)
    {
        foreach (MemberRunner runner in _runners)
        {
            runner.DecayState(factor);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Step(ReadOnlySpan<float> block, Span<float> output, bool updateCmn = true)
    {
        _mel.Compute(block, _rawMel);
        if (_runners.Length == 1)
        {
            _runners[0].Step(_rawMel, output, updateCmn);
            return;
        }

        _runners[0].Step(_rawMel, output, updateCmn);
        float[] scratch = _scratch!;
        for (int member = 1; member < _runners.Length; member++)
        {
            _runners[member].Step(_rawMel, scratch, updateCmn);
            for (int index = 0; index < Outputs; index++)
            {
                output[index] += scratch[index];
            }
        }

        float invCount = 1.0f / _runners.Length;
        for (int index = 0; index < Outputs; index++)
        {
            output[index] *= invCount;
        }
    }

    private sealed class MemberRunner
    {
        private readonly FaceModelMember _member;
        private readonly GruLayer[] _layers;
        private readonly float[] _ema = new float[MelFeatures.Bands];
        private readonly float[] _previous = new float[MelFeatures.Bands];
        private readonly float[] _convWindow;
        private readonly float[] _encoded;
        private readonly int _inputChannels;
        private readonly int _convKernel;
        private readonly float _cmnAlpha;
        private readonly bool _useDelta;

        public MemberRunner(FaceModelMember member)
        {
            _member = member;
            _layers = [.. member.Layers.Select(weights => new GruLayer(weights))];
            _inputChannels = member.InputChannels;
            _convKernel = member.Header.ConvKernel;
            _cmnAlpha = member.Header.CmnAlpha;
            _useDelta = member.Header.UseDelta;
            _convWindow = new float[_convKernel * _inputChannels];
            _encoded = new float[member.Header.Hidden];
        }

        public void Reset()
        {
            Array.Clear(_ema);
            Array.Clear(_previous);
            Array.Clear(_convWindow);
            foreach (GruLayer layer in _layers)
            {
                layer.Reset();
            }
        }

        public void DecayState(float factor)
        {
            foreach (GruLayer layer in _layers)
            {
                layer.DecayState(factor);
            }
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        public void Step(float[] rawMel, Span<float> output, bool updateCmn = true)
        {
            PushFrames(rawMel, updateCmn);
            _member.Encode.Multiply(_convWindow, _member.EncodeBias, _encoded);
            int index = 0;
            if (Fma.IsSupported && Avx2.IsSupported)
            {
                ref float encRef = ref MemoryMarshal.GetArrayDataReference(_encoded);
                int vecLimit = _encoded.Length - (_encoded.Length % Vector256<float>.Count);
                for (; index < vecLimit; index += Vector256<float>.Count)
                {
                    nuint off = (nuint)index;
                    Vector256.StoreUnsafe(VectorActivations.SiLu(Vector256.LoadUnsafe(ref encRef, off)), ref encRef, off);
                }
            }

            for (; index < _encoded.Length; index++)
            {
                float value = _encoded[index];
                _encoded[index] = value / (1.0f + MathF.Exp(-value));
            }

            ReadOnlySpan<float> signal = _encoded;
            foreach (GruLayer layer in _layers)
            {
                layer.Step(signal);
                signal = layer.State;
            }

            _member.Decode.Multiply(signal, _member.DecodeBias, output);
        }

        [MethodImpl(MethodImplOptions.AggressiveOptimization)]
        private void PushFrames(float[] rawMel, bool updateCmn)
        {
            int keep = (_convKernel - 2) * _inputChannels;
            if (keep > 0)
            {
                Array.Copy(_convWindow, 2 * _inputChannels, _convWindow, 0, keep);
            }

            float[] mean = _member.Mean;
            float[] scale = _member.Scale;
            bool useCmn = _cmnAlpha > 0.0f;
            int cmnOffset = MelFeatures.Bands;
            int deltaOffset = useCmn ? MelFeatures.Bands * 2 : MelFeatures.Bands;

            for (int frame = 0; frame < 2; frame++)
            {
                int srcOffset = frame * MelFeatures.Bands;
                int dstOffset = keep + (frame * _inputChannels);
                for (int band = 0; band < MelFeatures.Bands; band++)
                {
                    float norm = (rawMel[srcOffset + band] - mean[band]) * scale[band];
                    _convWindow[dstOffset + band] = norm;
                    if (useCmn)
                    {
                        if (updateCmn)
                        {
                            _ema[band] += _cmnAlpha * (norm - _ema[band]);
                        }

                        _convWindow[dstOffset + cmnOffset + band] = norm - _ema[band];
                    }

                    if (_useDelta)
                    {
                        _convWindow[dstOffset + deltaOffset + band] = norm - _previous[band];
                        _previous[band] = norm;
                    }
                }
            }
        }
    }
}
