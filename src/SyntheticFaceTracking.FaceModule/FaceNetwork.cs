using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class FaceNetwork
{
    private readonly FaceModel _model;
    private readonly MelFeatures _mel = new();
    private readonly GruLayer[] _layers;
    private readonly float[] _rawMel = new float[MelFeatures.Count];
    private readonly float[] _ema = new float[MelFeatures.Bands];
    private readonly float[] _previous = new float[MelFeatures.Bands];
    private readonly float[] _convWindow;
    private readonly float[] _encoded;
    private readonly int _inputChannels;
    private readonly int _convKernel;
    private readonly float _cmnAlpha;
    private readonly bool _useDelta;

    public FaceNetwork(FaceModel model)
    {
        _model = model;
        _layers = [.. model.Layers.Select(weights => new GruLayer(weights))];
        _inputChannels = model.InputChannels;
        _convKernel = model.Header.ConvKernel;
        _cmnAlpha = model.Header.CmnAlpha;
        _useDelta = model.Header.UseDelta;
        _convWindow = new float[_convKernel * _inputChannels];
        _encoded = new float[model.Header.Hidden];
    }

    public int Outputs => _model.Header.Outputs;

    public void Reset()
    {
        _mel.Reset();
        Array.Clear(_ema);
        Array.Clear(_previous);
        Array.Clear(_convWindow);
        foreach (GruLayer layer in _layers)
        {
            layer.Reset();
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Step(ReadOnlySpan<float> block, Span<float> output)
    {
        _mel.Compute(block, _rawMel);
        PushFrames();
        _model.Encode.Multiply(_convWindow, _model.EncodeBias, _encoded);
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

        _model.Decode.Multiply(signal, _model.DecodeBias, output);
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    private void PushFrames()
    {
        int keep = (_convKernel - 2) * _inputChannels;
        if (keep > 0)
        {
            Array.Copy(_convWindow, 2 * _inputChannels, _convWindow, 0, keep);
        }

        float[] mean = _model.Mean;
        float[] scale = _model.Scale;
        bool useCmn = _cmnAlpha > 0.0f;
        int cmnOffset = MelFeatures.Bands;
        int deltaOffset = useCmn ? MelFeatures.Bands * 2 : MelFeatures.Bands;

        for (int frame = 0; frame < 2; frame++)
        {
            int srcOffset = frame * MelFeatures.Bands;
            int dstOffset = keep + (frame * _inputChannels);
            for (int band = 0; band < MelFeatures.Bands; band++)
            {
                float norm = (_rawMel[srcOffset + band] - mean[band]) * scale[band];
                _convWindow[dstOffset + band] = norm;
                if (useCmn)
                {
                    _ema[band] += _cmnAlpha * (norm - _ema[band]);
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
