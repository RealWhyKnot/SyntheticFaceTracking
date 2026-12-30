using SyntheticFaceTracking.FaceModule.Eye.Capture;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal interface IScreenFrameSource : IDisposable
{
    CaptureStatus TryCapture(Span<byte> lumaBuffer, out CapturedFrameInfo info);

    CaptureStatus TryCapture(Span<byte> lumaBuffer, Span<float> rgbBuffer, out CapturedFrameInfo info)
    {
        CaptureStatus status = TryCapture(lumaBuffer, out info);
        if (status == CaptureStatus.Captured && !rgbBuffer.IsEmpty)
        {
            BgraLumaConverter.ExpandLumaToRgb(lumaBuffer, rgbBuffer);
        }

        return status;
    }
}
