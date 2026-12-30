using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct OpenVrPose(
    bool HasHmd,
    float HeadYawRadPerSec,
    float HeadPitchRadPerSec,
    bool LeftHandValid,
    float LeftHandNormX,
    float LeftHandNormY,
    float LeftHandDepthM,
    bool RightHandValid,
    float RightHandNormX,
    float RightHandNormY,
    float RightHandDepthM)
{
    public static OpenVrPose None => default;
}
