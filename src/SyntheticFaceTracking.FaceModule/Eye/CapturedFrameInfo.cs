using SyntheticFaceTracking.FaceModule.Eye.Capture;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal readonly record struct CapturedFrameInfo(
    int SourceWidth,
    int SourceHeight,
    bool IsForeground,
    bool IsOccludedFallback,
    bool WindowFound,
    CaptureWindowKind WindowKind = CaptureWindowKind.None);
