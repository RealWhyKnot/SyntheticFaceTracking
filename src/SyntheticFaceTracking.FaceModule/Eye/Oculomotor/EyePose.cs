using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Oculomotor;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct EyePose(
    float LeftGazeX,
    float LeftGazeY,
    float RightGazeX,
    float RightGazeY,
    float LeftOpenness,
    float RightOpenness,
    float PupilDiameterMm,
    float EyeWideLeft,
    float EyeWideRight,
    float EyeSquintLeft,
    float EyeSquintRight,
    float BrowInnerUpLeft,
    float BrowInnerUpRight,
    float BrowOuterUpLeft,
    float BrowOuterUpRight,
    float BrowLowererLeft,
    float BrowLowererRight,
    float BrowPinchLeft,
    float BrowPinchRight)
{
    public static EyePose Neutral { get; } = new(
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        1.0f,
        1.0f,
        4.5f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f,
        0.0f);
}
