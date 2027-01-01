namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal readonly record struct WindowCandidate(
    nint Handle,
    string Title,
    string ClassName,
    string? ProcessName);
