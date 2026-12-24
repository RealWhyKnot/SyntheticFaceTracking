namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal readonly record struct TargetWindowInfo(
    nint Handle,
    ScreenRect ClientRect,
    bool IsForeground,
    float VisibleFraction,
    bool CursorVisible,
    float CursorNormX,
    float CursorNormY);
