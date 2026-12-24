namespace SyntheticFaceTracking.FaceModule.Eye;

internal interface IScreenFrameSource : IDisposable
{
    CaptureStatus TryCapture(Span<byte> lumaBuffer, out CapturedFrameInfo info);
}
