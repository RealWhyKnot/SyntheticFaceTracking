using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct FaceAnchor(
    float CenterX,
    float CenterY,
    float EyeHalfSpanX,
    float Confidence,
    bool IsBrightEyes);
