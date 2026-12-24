using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

[StructLayout(LayoutKind.Sequential)]
internal unsafe struct VdFaceState
{
    public const int ExpressionCount = 70;
    public const int ConfidenceCount = 2;
    public const byte FaceValidFlag = 0b0001;

    public byte FaceFlags;
    [MarshalAs(UnmanagedType.I1)]
    public bool IsEyeFollowingBlendshapesValid;
    public fixed float ExpressionWeights[ExpressionCount];
    public fixed float ExpressionConfidences[ConfidenceCount];
    [MarshalAs(UnmanagedType.I1)]
    public bool LeftEyeIsValid;
    [MarshalAs(UnmanagedType.I1)]
    public bool RightEyeIsValid;
    public VdPose LeftEyePose;
    public VdPose RightEyePose;
    public float LeftEyeConfidence;
    public float RightEyeConfidence;

    public static int Size => sizeof(VdFaceState);

    public readonly bool IsFaceValid => (FaceFlags & FaceValidFlag) != 0;

    public readonly bool IsEyeValid => LeftEyeIsValid || RightEyeIsValid;

    public readonly bool IsTrackingActive() => IsEyeValid || IsEyeFollowingBlendshapesValid || IsFaceValid;

    public static VdFaceState FromBytes(ReadOnlySpan<byte> raw)
    {
        return raw.Length < Size
            ? throw new ArgumentException($"FaceState needs {Size} bytes, got {raw.Length}", nameof(raw))
            : Unsafe.ReadUnaligned<VdFaceState>(ref MemoryMarshal.GetReference(raw));
    }

    public readonly float Expression(int index)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(index);
        ArgumentOutOfRangeException.ThrowIfGreaterThanOrEqual(index, ExpressionCount);
        return ExpressionWeights[index];
    }
}
