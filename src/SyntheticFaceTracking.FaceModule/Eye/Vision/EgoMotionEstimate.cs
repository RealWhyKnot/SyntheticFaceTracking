using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct EgoMotionEstimate(
    float ShiftX,
    float ShiftY,
    float RadialZoom,
    float Roll,
    float Confidence,
    bool IsSceneCut,
    float MeanResidual);
