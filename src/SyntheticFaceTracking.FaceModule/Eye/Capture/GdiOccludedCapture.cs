using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class GdiOccludedCapture : IDisposable
{
    private const int MaxWindowDimension = 16384;
    private const long GdiError = -1;
    private static readonly TimeSpan CaptureInterval = TimeSpan.FromMilliseconds(50);

    private readonly TimeProvider _time;

    private SafeGdiDcHandle? _smallDc;
    private SafeGdiObjectHandle? _smallBmp;
    private long _oldSmallBmp;
    private long _smallBits;
    private SafeGdiDcHandle? _fullDc;
    private SafeGdiObjectHandle? _fullBmp;
    private long _oldFullBmp;
    private int _fullWidth;
    private int _fullHeight;
    private long _lastCaptureAt;

    public GdiOccludedCapture(TimeProvider time)
    {
        _time = time;
    }

    public CaptureStatus TryCapture(TargetWindowInfo target, Span<byte> lumaBuffer) =>
        TryCapture(target, lumaBuffer, []);

    public CaptureStatus TryCapture(TargetWindowInfo target, Span<byte> lumaBuffer, Span<float> rgbBuffer)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lumaBuffer.Length, FrameGeometry.PixelCount, nameof(lumaBuffer));

        long now = _time.GetTimestamp();
        if (_lastCaptureAt != 0 && _time.GetElapsedTime(_lastCaptureAt, now) < CaptureInterval)
        {
            return CaptureStatus.Unchanged;
        }

        if (!Win32CaptureNative.GetWindowRect(target.Handle, out ScreenRect winRect)
            || winRect.Width is < 160 or > MaxWindowDimension
            || winRect.Height is < 120 or > MaxWindowDimension
            || !EnsureBuffers(winRect.Width, winRect.Height)
            || _fullDc is null
            || _smallDc is null)
        {
            return CaptureStatus.Faulted;
        }

        if (!Win32CaptureNative.PrintWindow(target.Handle, _fullDc.Pointer, Win32CaptureNative.PwRenderFullContent))
        {
            return CaptureStatus.Faulted;
        }

        int srcX = Math.Clamp(target.ClientRect.Left - winRect.Left, 0, winRect.Width - 1);
        int srcY = Math.Clamp(target.ClientRect.Top - winRect.Top, 0, winRect.Height - 1);
        int srcW = Math.Clamp(target.ClientRect.Width, 1, winRect.Width - srcX);
        int srcH = Math.Clamp(target.ClientRect.Height, 1, winRect.Height - srcY);

        if (!Win32CaptureNative.StretchBlt(
                _smallDc.Pointer,
                0,
                0,
                FrameGeometry.Width,
                FrameGeometry.Height,
                _fullDc.Pointer,
                srcX,
                srcY,
                srcW,
                srcH,
                Win32CaptureNative.Srccopy))
        {
            return CaptureStatus.Faulted;
        }

        BgraLumaConverter.ConvertToLumaAndRgb((byte*)(nint)_smallBits, FrameGeometry.Width * 4, lumaBuffer, rgbBuffer);
        _lastCaptureAt = now;
        return CaptureStatus.Captured;
    }

    public void Release()
    {
        ReleaseFullBuffer();
        if (_smallDc is not null)
        {
            if (_oldSmallBmp is not 0 and not GdiError)
            {
                _ = Win32CaptureNative.SelectObject(_smallDc.Pointer, (nint)_oldSmallBmp);
                _oldSmallBmp = 0;
            }

            _smallDc.Dispose();
            _smallDc = null;
        }

        _smallBmp?.Dispose();
        _smallBmp = null;
        _smallBits = 0;
        _lastCaptureAt = 0;
    }

    public void Dispose() => Release();

    private bool EnsureBuffers(int width, int height)
    {
        nint screenDc = Win32CaptureNative.GetDC(0);
        if (screenDc == 0)
        {
            return false;
        }

        try
        {
            if (_smallDc is null && !CreateSmallBuffer(screenDc))
            {
                return false;
            }

            if (_fullDc is null || _fullWidth != width || _fullHeight != height)
            {
                ReleaseFullBuffer();
                nint fullDc = Win32CaptureNative.CreateCompatibleDC(screenDc);
                nint fullBmp = Win32CaptureNative.CreateCompatibleBitmap(screenDc, width, height);
                if (fullDc == 0 || fullBmp == 0)
                {
                    if (fullBmp != 0)
                    {
                        _ = Win32CaptureNative.DeleteObject(fullBmp);
                    }

                    if (fullDc != 0)
                    {
                        _ = Win32CaptureNative.DeleteDC(fullDc);
                    }

                    return false;
                }

                _fullDc = new SafeGdiDcHandle(fullDc);
                _fullBmp = new SafeGdiObjectHandle(fullBmp);
                long previousBmp = Win32CaptureNative.SelectObject(fullDc, fullBmp);
                if (previousBmp is 0 or GdiError)
                {
                    ReleaseFullBuffer();
                    return false;
                }

                _oldFullBmp = previousBmp;
                _fullWidth = width;
                _fullHeight = height;
            }

            return true;
        }
        finally
        {
            _ = Win32CaptureNative.ReleaseDC(0, screenDc);
        }
    }

    private bool CreateSmallBuffer(nint screenDc)
    {
        nint smallDc = Win32CaptureNative.CreateCompatibleDC(screenDc);
        var info = new Win32CaptureNative.BitmapInfo
        {
            Header = new Win32CaptureNative.BitmapInfoHeader
            {
                Size = (uint)Marshal.SizeOf<Win32CaptureNative.BitmapInfoHeader>(),
                Width = FrameGeometry.Width,
                Height = -FrameGeometry.Height,
                Planes = 1,
                BitCount = 32,
            },
        };
        nint smallBmp = Win32CaptureNative.CreateDIBSection(screenDc, in info, Win32CaptureNative.DibRgbColors, out nint smallBits, 0, 0);
        if (smallDc == 0 || smallBmp == 0 || smallBits == 0)
        {
            if (smallBmp != 0)
            {
                _ = Win32CaptureNative.DeleteObject(smallBmp);
            }

            if (smallDc != 0)
            {
                _ = Win32CaptureNative.DeleteDC(smallDc);
            }

            _smallBits = 0;
            return false;
        }

        _smallBits = smallBits;
        _smallDc = new SafeGdiDcHandle(smallDc);
        _smallBmp = new SafeGdiObjectHandle(smallBmp);
        long previousBmp = Win32CaptureNative.SelectObject(smallDc, smallBmp);
        if (previousBmp is 0 or GdiError)
        {
            Release();
            return false;
        }

        _oldSmallBmp = previousBmp;
        _ = Win32CaptureNative.SetStretchBltMode(smallDc, Win32CaptureNative.ColorOnColor);
        return true;
    }

    private void ReleaseFullBuffer()
    {
        if (_fullDc is not null)
        {
            if (_oldFullBmp is not 0 and not GdiError)
            {
                _ = Win32CaptureNative.SelectObject(_fullDc.Pointer, (nint)_oldFullBmp);
                _oldFullBmp = 0;
            }

            _fullDc.Dispose();
            _fullDc = null;
        }

        _fullBmp?.Dispose();
        _fullBmp = null;
        _fullWidth = 0;
        _fullHeight = 0;
    }
}
