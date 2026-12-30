using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal static unsafe class WgcWinRtInterop
{
    internal const int MinCaptureDimension = 32;

    public static ScreenRect ComputeClientCrop(
        ScreenRect windowBounds,
        ScreenRect clientRect,
        int contentWidth,
        int contentHeight)
    {
        if (contentWidth < MinCaptureDimension || contentHeight < MinCaptureDimension)
        {
            return new ScreenRect(0, 0, Math.Max(0, contentWidth), Math.Max(0, contentHeight));
        }

        if (windowBounds.Width < MinCaptureDimension
            || windowBounds.Height < MinCaptureDimension
            || clientRect.Width < MinCaptureDimension
            || clientRect.Height < MinCaptureDimension)
        {
            return new ScreenRect(0, 0, contentWidth, contentHeight);
        }

        double scaleX = (double)contentWidth / windowBounds.Width;
        double scaleY = (double)contentHeight / windowBounds.Height;
        int left = (int)Math.Round((clientRect.Left - windowBounds.Left) * scaleX);
        int top = (int)Math.Round((clientRect.Top - windowBounds.Top) * scaleY);
        int right = (int)Math.Round((clientRect.Right - windowBounds.Left) * scaleX);
        int bottom = (int)Math.Round((clientRect.Bottom - windowBounds.Top) * scaleY);

        left = Math.Clamp(left, 0, contentWidth - 1);
        top = Math.Clamp(top, 0, contentHeight - 1);
        right = Math.Clamp(right, left + 1, contentWidth);
        bottom = Math.Clamp(bottom, top + 1, contentHeight);
        return (right - left) >= 16 && (bottom - top) >= 16
            ? new ScreenRect(left, top, right, bottom)
            : new ScreenRect(0, 0, contentWidth, contentHeight);
    }

    public static SafeComHandle? CreateDirect3DDevice(nint devicePtr)
    {
        Guid iidDxgiDevice = Win32CaptureNative.IidDxgiDevice;
        if (Marshal.QueryInterface(devicePtr, in iidDxgiDevice, out nint dxgiPtr) != 0 || dxgiPtr == 0)
        {
            ReleaseRawCom(dxgiPtr);
            return null;
        }

        using var dxgiDevice = new SafeComHandle(dxgiPtr);
        if (Win32CaptureNative.CreateDirect3D11DeviceFromDXGIDevice(dxgiPtr, out nint inspPtr) != 0 || inspPtr == 0)
        {
            ReleaseRawCom(inspPtr);
            return null;
        }

        using var inspectable = new SafeComHandle(inspPtr);
        Guid iidDirect3D = Win32CaptureNative.IidDirect3DDevice;
        if (Marshal.QueryInterface(inspPtr, in iidDirect3D, out nint d3dDevPtr) != 0 || d3dDevPtr == 0)
        {
            ReleaseRawCom(d3dDevPtr);
            return null;
        }

        return new SafeComHandle(d3dDevPtr);
    }

    public static bool TryDisableCursorCapture(nint sessionPtr)
    {
        Guid iidSession2 = Win32CaptureNative.IidGraphicsCaptureSession2;
        if (Marshal.QueryInterface(sessionPtr, in iidSession2, out nint session2Ptr) != 0 || session2Ptr == 0)
        {
            ReleaseRawCom(session2Ptr);
            return false;
        }

        using var session2 = new SafeComHandle(session2Ptr);
        var putCursor = (delegate* unmanaged[Stdcall]<nint, byte, int>)(*(nint**)session2Ptr)[7];
        return putCursor(session2Ptr, 0) == 0;
    }

    public static void TryDisableCaptureBorder(nint sessionPtr)
    {
        Guid iidSession3 = Win32CaptureNative.IidGraphicsCaptureSession3;
        if (Marshal.QueryInterface(sessionPtr, in iidSession3, out nint session3Ptr) != 0 || session3Ptr == 0)
        {
            ReleaseRawCom(session3Ptr);
            return;
        }

        using var session3 = new SafeComHandle(session3Ptr);
        var putBorder = (delegate* unmanaged[Stdcall]<nint, byte, int>)(*(nint**)session3Ptr)[7];
        _ = putBorder(session3Ptr, 0);
    }

    public static SafeComHandle? ExtractFrameTexture(nint framePtr)
    {
        var getSurface = (delegate* unmanaged[Stdcall]<nint, out nint, int>)(*(nint**)framePtr)[6];
        if (getSurface(framePtr, out nint surfacePtr) != 0 || surfacePtr == 0)
        {
            ReleaseRawCom(surfacePtr);
            return null;
        }

        using var surface = new SafeComHandle(surfacePtr);
        Guid iidAccess = Win32CaptureNative.IidDirect3DDxgiInterfaceAccess;
        if (Marshal.QueryInterface(surfacePtr, in iidAccess, out nint accessPtr) != 0 || accessPtr == 0)
        {
            ReleaseRawCom(accessPtr);
            return null;
        }

        using var access = new SafeComHandle(accessPtr);
        Guid iidTex = Win32CaptureNative.IidD3d11Texture2D;
        var getInterface = (delegate* unmanaged[Stdcall]<nint, in Guid, out nint, int>)(*(nint**)accessPtr)[3];
        if (getInterface(accessPtr, in iidTex, out nint texPtr) != 0 || texPtr == 0)
        {
            ReleaseRawCom(texPtr);
            return null;
        }

        return new SafeComHandle(texPtr);
    }

    public static ScreenRect ReadWindowBounds(nint hwnd) =>
        Win32CaptureNative.DwmGetWindowAttribute(
                hwnd,
                Win32CaptureNative.DwmaExtendedFrameBounds,
                out ScreenRect extended,
                Marshal.SizeOf<ScreenRect>()) == 0
            && extended.Width >= MinCaptureDimension
            && extended.Height >= MinCaptureDimension
            ? extended
            : Win32CaptureNative.GetWindowRect(hwnd, out ScreenRect raw) ? raw : default;

    public static SafeComHandle? TryGetActivationFactory(string className, in Guid iid)
    {
        fixed (char* ptr = className)
        {
            if (Win32CaptureNative.WindowsCreateStringReference(
                    ptr,
                    (uint)className.Length,
                    out Win32CaptureNative.HstringHeader _,
                    out nint hstring) != 0
                || hstring == 0)
            {
                return null;
            }

            if (Win32CaptureNative.RoGetActivationFactory(hstring, in iid, out nint factoryPtr) != 0 || factoryPtr == 0)
            {
                ReleaseRawCom(factoryPtr);
                return null;
            }

            return new SafeComHandle(factoryPtr);
        }
    }

    public static void CloseComPointer(nint pointer)
    {
        if (pointer == 0)
        {
            return;
        }

        Guid iidClosable = Win32CaptureNative.IidClosable;
        if (Marshal.QueryInterface(pointer, in iidClosable, out nint closablePtr) == 0 && closablePtr != 0)
        {
            try
            {
                var close = (delegate* unmanaged[Stdcall]<nint, int>)(*(nint**)closablePtr)[6];
                _ = close(closablePtr);
            }
            finally
            {
                _ = Marshal.Release(closablePtr);
            }
        }
    }

    public static void CloseAndReleaseRaw(nint pointer)
    {
        if (pointer == 0)
        {
            return;
        }

        try
        {
            CloseComPointer(pointer);
        }
        finally
        {
            _ = Marshal.Release(pointer);
        }
    }

    public static void CloseAndDispose(ref SafeComHandle? handle)
    {
        if (handle is null)
        {
            return;
        }

        try
        {
            CloseComPointer(handle.Pointer);
        }
        finally
        {
            handle.Dispose();
            handle = null;
        }
    }

    public static void DisposeCom(ref SafeComHandle? handle)
    {
        handle?.Dispose();
        handle = null;
    }

    public static void ReleaseRawCom(nint pointer)
    {
        if (pointer != 0)
        {
            _ = Marshal.Release(pointer);
        }
    }
}
