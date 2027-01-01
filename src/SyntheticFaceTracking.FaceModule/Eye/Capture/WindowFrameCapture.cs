namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed class WindowFrameCapture : IScreenFrameSource
{
    private static readonly TimeSpan WgcRetryBackoff = TimeSpan.FromSeconds(5);

    private readonly VrChatWindowLocator _locator;
    private readonly WgcFrameCapture _wgc;
    private readonly GdiOccludedCapture _gdiFallback;
    private readonly TimeProvider _time;
    private nint _lastTargetHandle;
    private long _wgcRetryAt;

    public WindowFrameCapture(TimeProvider time, string? targetWindowFilter = null)
    {
        _time = time;
        _locator = new VrChatWindowLocator(time, targetWindowFilter);
        _wgc = new WgcFrameCapture(time);
        _gdiFallback = new GdiOccludedCapture(time);
    }

    public CaptureStatus TryCapture(Span<byte> lumaBuffer, out CapturedFrameInfo info) =>
        TryCapture(lumaBuffer, [], out info);

    public CaptureStatus TryCapture(Span<byte> lumaBuffer, Span<float> rgbBuffer, out CapturedFrameInfo info)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lumaBuffer.Length, FrameGeometry.PixelCount, nameof(lumaBuffer));

        if (!_locator.TryLocate(out TargetWindowInfo target))
        {
            _wgc.Release();
            _gdiFallback.Release();
            _lastTargetHandle = 0;
            _wgcRetryAt = 0;
            info = default;
            return CaptureStatus.NoWindow;
        }

        if (target.Handle != _lastTargetHandle)
        {
            _lastTargetHandle = target.Handle;
            _wgcRetryAt = 0;
        }

        long now = _time.GetTimestamp();
        if (now >= _wgcRetryAt)
        {
            CaptureStatus wgcStatus = _wgc.TryCapture(target, lumaBuffer, rgbBuffer);
            if (wgcStatus != CaptureStatus.Faulted)
            {
                _gdiFallback.Release();
                info = BuildInfo(target, isOccludedFallback: false);
                return wgcStatus;
            }

            _wgcRetryAt = now + (long)(WgcRetryBackoff.TotalSeconds * _time.TimestampFrequency);
        }

        CaptureStatus gdiStatus = _gdiFallback.TryCapture(target, lumaBuffer, rgbBuffer);
        info = BuildInfo(target, isOccludedFallback: true);
        return gdiStatus;
    }

    public void Dispose()
    {
        _wgc.Dispose();
        _gdiFallback.Dispose();
    }

    private static CapturedFrameInfo BuildInfo(TargetWindowInfo target, bool isOccludedFallback) =>
        new(
            target.ClientRect.Width,
            target.ClientRect.Height,
            target.IsForeground,
            isOccludedFallback,
            WindowFound: true,
            WindowKind: target.Kind);
}
