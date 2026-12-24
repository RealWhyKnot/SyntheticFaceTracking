using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

[StructLayout(LayoutKind.Auto)]
internal readonly record struct SalientCluster(
    float CenterX,
    float CenterY,
    float HeadBiasY,
    float Energy,
    float Novelty,
    float AreaFraction,
    float BoundingWidth,
    float BoundingHeight);
