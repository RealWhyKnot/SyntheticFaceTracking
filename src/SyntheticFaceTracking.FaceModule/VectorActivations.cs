using System.Runtime.CompilerServices;
using System.Runtime.Intrinsics;
using System.Runtime.Intrinsics.X86;

namespace SyntheticFaceTracking.FaceModule;

internal static class VectorActivations
{
    private static readonly Vector256<float> InvLn2 = Vector256.Create(1.4426950408889634f);
    private static readonly Vector256<float> Ln2Hi = Vector256.Create(0.693359375f);
    private static readonly Vector256<float> Ln2Lo = Vector256.Create(-2.12194440e-4f);
    private static readonly Vector256<float> C5 = Vector256.Create(0.00833333377f);
    private static readonly Vector256<float> C4 = Vector256.Create(0.0416666679f);
    private static readonly Vector256<float> C3 = Vector256.Create(0.166666672f);
    private static readonly Vector256<float> C2 = Vector256.Create(0.5f);
    private static readonly Vector256<float> One = Vector256.Create(1.0f);
    private static readonly Vector256<float> Two = Vector256.Create(2.0f);
    private static readonly Vector256<float> MinExp = Vector256.Create(-20.0f);
    private static readonly Vector256<float> MaxExp = Vector256.Create(20.0f);
    private static readonly Vector256<int> Bias127 = Vector256.Create(127);

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> FastExp(Vector256<float> value)
    {
        Vector256<float> clamped = Avx.Min(Avx.Max(value, MinExp), MaxExp);
        Vector256<float> exponent = Avx.RoundToNearestInteger(Avx.Multiply(clamped, InvLn2));
        Vector256<float> remainder = Fma.MultiplyAddNegated(exponent, Ln2Hi, clamped);
        remainder = Fma.MultiplyAddNegated(exponent, Ln2Lo, remainder);

        Vector256<float> polynomial = Fma.MultiplyAdd(C5, remainder, C4);
        polynomial = Fma.MultiplyAdd(polynomial, remainder, C3);
        polynomial = Fma.MultiplyAdd(polynomial, remainder, C2);
        polynomial = Fma.MultiplyAdd(polynomial, remainder, One);
        polynomial = Fma.MultiplyAdd(polynomial, remainder, One);

        Vector256<int> pow2Bits = Avx2.ShiftLeftLogical(Avx2.Add(Avx.ConvertToVector256Int32(exponent), Bias127), 23);
        return Avx.Multiply(polynomial, pow2Bits.AsSingle());
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Sigmoid(Vector256<float> value) =>
        Avx.Divide(One, Avx.Add(One, FastExp(Avx.Subtract(Vector256<float>.Zero, value))));

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> Tanh(Vector256<float> value)
    {
        Vector256<float> sigmoid = Sigmoid(Avx.Multiply(Two, value));
        return Fma.MultiplyAdd(Two, sigmoid, Vector256.Create(-1.0f));
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    public static Vector256<float> SiLu(Vector256<float> value) =>
        Avx.Multiply(value, Sigmoid(value));
}
