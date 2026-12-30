using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal sealed class GruLayer
{
    private readonly GruWeights _weights;
    private readonly int _size;
    private readonly float[] _state;
    private readonly float[] _fromInput;
    private readonly float[] _fromMemory;

    public GruLayer(GruWeights weights)
    {
        _weights = weights;
        _size = weights.Input.Columns;
        _state = new float[_size];
        _fromInput = new float[_size * 3];
        _fromMemory = new float[_size * 3];
    }

    public ReadOnlySpan<float> State => _state;

    public void Reset() => Array.Clear(_state);

    public void DecayState(float factor)
    {
        for (int index = 0; index < _state.Length; index++)
        {
            _state[index] *= factor;
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveOptimization)]
    public void Step(ReadOnlySpan<float> input)
    {
        _weights.Input.Multiply(input, _weights.InputBias, _fromInput);
        _weights.Memory.Multiply(_state, _weights.MemoryBias, _fromMemory);

        int index = 0;
        if (Fma.IsSupported && Avx2.IsSupported)
        {
            ref float inRef = ref MemoryMarshal.GetArrayDataReference(_fromInput);
            ref float memRef = ref MemoryMarshal.GetArrayDataReference(_fromMemory);
            ref float stRef = ref MemoryMarshal.GetArrayDataReference(_state);
            var one = Vector256.Create(1.0f);
            int vecLimit = _size - (_size % Vector256<float>.Count);

            for (; index < vecLimit; index += Vector256<float>.Count)
            {
                nuint rOff = (nuint)index;
                nuint uOff = (nuint)(_size + index);
                nuint cOff = (nuint)((_size * 2) + index);

                Vector256<float> reset = VectorActivations.Sigmoid(Avx.Add(
                    Vector256.LoadUnsafe(ref inRef, rOff),
                    Vector256.LoadUnsafe(ref memRef, rOff)));
                Vector256<float> keep = VectorActivations.Sigmoid(Avx.Add(
                    Vector256.LoadUnsafe(ref inRef, uOff),
                    Vector256.LoadUnsafe(ref memRef, uOff)));
                Vector256<float> fresh = VectorActivations.Tanh(Fma.MultiplyAdd(
                    reset,
                    Vector256.LoadUnsafe(ref memRef, cOff),
                    Vector256.LoadUnsafe(ref inRef, cOff)));
                var state = Vector256.LoadUnsafe(ref stRef, rOff);
                Vector256<float> next = Fma.MultiplyAdd(Avx.Subtract(one, keep), fresh, Avx.Multiply(keep, state));
                Vector256.StoreUnsafe(next, ref stRef, rOff);
            }
        }

        for (; index < _size; index++)
        {
            int update = _size + index;
            int candidate = (_size * 2) + index;
            float reset = Sigmoid(_fromInput[index] + _fromMemory[index]);
            float keep = Sigmoid(_fromInput[update] + _fromMemory[update]);
            float fresh = MathF.Tanh(_fromInput[candidate] + (reset * _fromMemory[candidate]));
            _state[index] = ((1.0f - keep) * fresh) + (keep * _state[index]);
        }
    }

    private static float Sigmoid(float value) => 1.0f / (1.0f + MathF.Exp(-value));
}
