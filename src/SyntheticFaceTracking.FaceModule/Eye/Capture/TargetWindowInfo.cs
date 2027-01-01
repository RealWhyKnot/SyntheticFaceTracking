namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal readonly record struct TargetWindowInfo(
    nint Handle,
    ScreenRect ClientRect,
    bool IsForeground,
    CaptureWindowKind Kind = CaptureWindowKind.None);
