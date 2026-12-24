namespace SyntheticFaceTracking.FaceModule.Eye.Vision;

internal readonly record struct VisionFrameResult(
    EgoMotionEstimate Ego,
    int ClusterCount,
    float FoveatedLuminance,
    float SceneLuminance,
    float ActiveCellFraction,
    float IdleFocusX,
    float IdleFocusY,
    float IdleFocusStrength,
    bool IsStereoMirror);
