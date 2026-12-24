using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class DxgiFrameCapture : IScreenFrameSource
{
    private const float DxgiVisibilityThreshold = 0.65f;
    private static readonly TimeSpan RetryBackoff = TimeSpan.FromSeconds(2);

    private readonly VrChatWindowLocator _locator;
    private readonly GdiOccludedCapture _occludedFallback;
    private readonly DxgiVideoProcessor _videoProcessor = new();
    private readonly TimeProvider _time;

    private SafeComHandle? _device;
    private SafeComHandle? _context;
    private SafeComHandle? _duplication;
    private SafeComHandle? _gpuSmall;
    private SafeComHandle? _staging0;
    private SafeComHandle? _staging1;
    private long _currentMonitorId;
    private ScreenRect _monitorRect;
    private ScreenRect _lastClientRect;
    private int _writeSlot;
    private bool _hasBufferedFrame;
    private long _dxgiRetryAt;

    public DxgiFrameCapture(TimeProvider time, string? targetWindowFilter = null)
    {
        _time = time;
        _locator = new VrChatWindowLocator(time, targetWindowFilter);
        _occludedFallback = new GdiOccludedCapture(time);
    }

    public CaptureStatus TryCapture(Span<byte> lumaBuffer, out CapturedFrameInfo info)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lumaBuffer.Length, FrameGeometry.PixelCount, nameof(lumaBuffer));

        if (!_locator.TryLocate(out TargetWindowInfo target))
        {
            ReleaseDxgi();
            _occludedFallback.Release();
            info = default;
            return CaptureStatus.NoWindow;
        }

        if (target.VisibleFraction >= DxgiVisibilityThreshold)
        {
            _occludedFallback.Release();
            CaptureStatus dxgiResult = TryCaptureDxgi(target, lumaBuffer);
            if (dxgiResult != CaptureStatus.Faulted)
            {
                info = BuildInfo(target, isOccludedFallback: false);
                return dxgiResult;
            }
        }
        else
        {
            ReleaseDxgi();
        }

        CaptureStatus occludedResult = _occludedFallback.TryCapture(target, lumaBuffer);
        info = BuildInfo(target, isOccludedFallback: true);
        return occludedResult;
    }

    public void Dispose()
    {
        ReleaseDxgi();
        _videoProcessor.Dispose();
        _occludedFallback.Dispose();
    }

    private static CapturedFrameInfo BuildInfo(TargetWindowInfo target, bool isOccludedFallback) =>
        new(
            target.ClientRect.Width,
            target.ClientRect.Height,
            target.IsForeground,
            isOccludedFallback,
            target.CursorVisible,
            target.CursorNormX,
            target.CursorNormY,
            WindowFound: true);

    private static void DisposeCom(ref SafeComHandle? handle)
    {
        handle?.Dispose();
        handle = null;
    }

    private CaptureStatus TryCaptureDxgi(TargetWindowInfo target, Span<byte> lumaBuffer)
    {
        if (!EnsureDxgiSession(target.Handle) || _duplication is null)
        {
            return CaptureStatus.Faulted;
        }

        ScreenRect visibleOnMonitor = target.ClientRect.Intersect(_monitorRect);
        if (visibleOnMonitor.Width < 32 || visibleOnMonitor.Height < 32)
        {
            return CaptureStatus.Faulted;
        }

        ScreenRect srcRect = visibleOnMonitor.Offset(-_monitorRect.Left, -_monitorRect.Top);
        if (target.ClientRect != _lastClientRect)
        {
            _lastClientRect = target.ClientRect;
            _hasBufferedFrame = false;
        }

        nint duplPtr = _duplication.Pointer;
        var acquire = (delegate* unmanaged[Stdcall]<nint, uint, out Win32CaptureNative.DxgiOutduplFrameInfo, out nint, int>)(*(nint**)duplPtr)[8];
        int hr = acquire(duplPtr, 0, out Win32CaptureNative.DxgiOutduplFrameInfo frameInfo, out nint desktopResPtr);
        if (hr == Win32CaptureNative.DxgiErrorWaitTimeout)
        {
            return CaptureStatus.Unchanged;
        }

        if (hr != 0)
        {
            ReleaseDxgi();
            _dxgiRetryAt = _time.GetTimestamp() + (long)(RetryBackoff.TotalSeconds * _time.TimestampFrequency);
            return CaptureStatus.Faulted;
        }

        using var desktopRes = new SafeComHandle(desktopResPtr);
        CaptureStatus result = ProcessDuplicationFrame(desktopRes, frameInfo, srcRect, lumaBuffer);
        if (result == CaptureStatus.Faulted)
        {
            ReleaseDxgi();
            _dxgiRetryAt = _time.GetTimestamp() + (long)(RetryBackoff.TotalSeconds * _time.TimestampFrequency);
        }

        return result;
    }

    private bool EnsureDxgiSession(nint windowHandle)
    {
        nint monitor = Win32CaptureNative.MonitorFromWindow(windowHandle, Win32CaptureNative.MonitorDefaultToNearest);
        if (monitor == 0)
        {
            return false;
        }

        if (_duplication is not null && _currentMonitorId == monitor)
        {
            return true;
        }

        long now = _time.GetTimestamp();
        if (now < _dxgiRetryAt)
        {
            return false;
        }

        if (!InitializeDxgiForMonitor(monitor))
        {
            _dxgiRetryAt = now + (long)(RetryBackoff.TotalSeconds * _time.TimestampFrequency);
            return false;
        }

        return true;
    }

    private CaptureStatus ProcessDuplicationFrame(
        SafeComHandle desktopRes,
        Win32CaptureNative.DxgiOutduplFrameInfo frameInfo,
        ScreenRect srcRect,
        Span<byte> lumaBuffer)
    {
        bool frameAcquired = true;
        try
        {
            if (frameInfo.AccumulatedFrames == 0 && _hasBufferedFrame)
            {
                return CaptureStatus.Unchanged;
            }

            Guid iidTex2D = Win32CaptureNative.IidD3d11Texture2D;
            if (Marshal.QueryInterface(desktopRes.Pointer, in iidTex2D, out nint desktopTexPtr) != 0 || desktopTexPtr == 0)
            {
                return CaptureStatus.Faulted;
            }

            using var desktopTex = new SafeComHandle(desktopTexPtr);
            if (_context is null
                || _gpuSmall is null
                || _staging0 is null
                || _staging1 is null
                || !_videoProcessor.Downscale(desktopTex.Pointer, _gpuSmall.Pointer, srcRect))
            {
                return CaptureStatus.Faulted;
            }

            nint writeTex = _writeSlot == 0 ? _staging0.Pointer : _staging1.Pointer;
            nint readTex = _hasBufferedFrame ? (_writeSlot == 0 ? _staging1.Pointer : _staging0.Pointer) : writeTex;

            nint ctxPtr = _context.Pointer;
            var copyRes = (delegate* unmanaged[Stdcall]<nint, nint, nint, void>)(*(nint**)ctxPtr)[47];
            copyRes(ctxPtr, writeTex, _gpuSmall.Pointer);

            ReleaseDuplicationFrame();
            frameAcquired = false;

            if (!ReadStagingToLuma(readTex, lumaBuffer))
            {
                return CaptureStatus.Faulted;
            }

            _writeSlot ^= 1;
            _hasBufferedFrame = true;
            return CaptureStatus.Captured;
        }
        finally
        {
            if (frameAcquired)
            {
                ReleaseDuplicationFrame();
            }
        }
    }

    private bool ReadStagingToLuma(nint stagingTex, Span<byte> lumaBuffer)
    {
        if (_context is null)
        {
            return false;
        }

        nint ctxPtr = _context.Pointer;
        var mapTex = (delegate* unmanaged[Stdcall]<nint, nint, uint, uint, uint, out Win32CaptureNative.D3d11MappedSubresource, int>)(*(nint**)ctxPtr)[14];
        if (mapTex(ctxPtr, stagingTex, 0, Win32CaptureNative.D3d11MapRead, 0, out Win32CaptureNative.D3d11MappedSubresource mapped) != 0
            || mapped.Data == 0)
        {
            return false;
        }

        try
        {
            if (mapped.RowPitch is < FrameGeometry.Width * 4 or > int.MaxValue)
            {
                return false;
            }

            BgraLumaConverter.Convert((byte*)mapped.Data, (int)mapped.RowPitch, lumaBuffer);
            return true;
        }
        finally
        {
            var unmapTex = (delegate* unmanaged[Stdcall]<nint, nint, uint, void>)(*(nint**)ctxPtr)[15];
            unmapTex(ctxPtr, stagingTex, 0);
        }
    }

    private void ReleaseDuplicationFrame()
    {
        if (_duplication is not null)
        {
            nint duplPtr = _duplication.Pointer;
            var releaseFrame = (delegate* unmanaged[Stdcall]<nint, int>)(*(nint**)duplPtr)[14];
            _ = releaseFrame(duplPtr);
        }
    }

    private bool InitializeDxgiForMonitor(nint targetMonitor)
    {
        ReleaseDxgi();

        Guid iidFactory1 = Win32CaptureNative.IidDxgiFactory1;
        if (Win32CaptureNative.CreateDXGIFactory1(in iidFactory1, out nint factoryPtr) != 0 || factoryPtr == 0)
        {
            return false;
        }

        using var factory = new SafeComHandle(factoryPtr);
        var enumAdapters = (delegate* unmanaged[Stdcall]<nint, uint, out nint, int>)(*(nint**)factoryPtr)[12];
        for (uint adapterIndex = 0; ; adapterIndex++)
        {
            int hr = enumAdapters(factoryPtr, adapterIndex, out nint adapterPtr);
            if (hr == Win32CaptureNative.DxgiErrorNotFound || adapterPtr == 0)
            {
                break;
            }

            if (hr != 0)
            {
                continue;
            }

            using var adapter = new SafeComHandle(adapterPtr);
            if (TryBindAdapterOutput(adapter.Pointer, targetMonitor))
            {
                return true;
            }
        }

        ReleaseDxgi();
        return false;
    }

    private bool TryBindAdapterOutput(nint adapter, nint targetMonitor)
    {
        var enumOutputs = (delegate* unmanaged[Stdcall]<nint, uint, out nint, int>)(*(nint**)adapter)[7];
        for (uint outputIndex = 0; ; outputIndex++)
        {
            int hr = enumOutputs(adapter, outputIndex, out nint outputPtr);
            if (hr == Win32CaptureNative.DxgiErrorNotFound || outputPtr == 0)
            {
                break;
            }

            if (hr != 0)
            {
                continue;
            }

            using var output = new SafeComHandle(outputPtr);
            var getDesc = (delegate* unmanaged[Stdcall]<nint, out Win32CaptureNative.DxgiOutputDesc, int>)(*(nint**)outputPtr)[7];
            if (getDesc(outputPtr, out Win32CaptureNative.DxgiOutputDesc desc) == 0
                && desc.AttachedToDesktop != 0
                && desc.Monitor == targetMonitor)
            {
                return CreateDeviceAndDuplication(adapter, output.Pointer, desc);
            }
        }

        return false;
    }

    private bool CreateDeviceAndDuplication(nint adapter, nint output, Win32CaptureNative.DxgiOutputDesc desc)
    {
        int hr = Win32CaptureNative.D3D11CreateDevice(
            adapter,
            Win32CaptureNative.D3dDriverTypeUnknown,
            0,
            Win32CaptureNative.D3d11CreateDeviceBgraSupport,
            0,
            0,
            Win32CaptureNative.D3d11SdkVersion,
            out nint devicePtr,
            out _,
            out nint contextPtr);
        if (hr != 0 || devicePtr == 0 || contextPtr == 0)
        {
            ReleaseRawCom(devicePtr);
            ReleaseRawCom(contextPtr);
            ReleaseDxgi();
            return false;
        }

        _device = new SafeComHandle(devicePtr);
        _context = new SafeComHandle(contextPtr);

        Guid iidOutput1 = Win32CaptureNative.IidDxgiOutput1;
        if (!_videoProcessor.Initialize(devicePtr, contextPtr)
            || Marshal.QueryInterface(output, in iidOutput1, out nint output1Ptr) != 0
            || output1Ptr == 0)
        {
            ReleaseDxgi();
            return false;
        }

        using var output1 = new SafeComHandle(output1Ptr);

        var dupOutput = (delegate* unmanaged[Stdcall]<nint, nint, out nint, int>)(*(nint**)output1Ptr)[22];
        if (dupOutput(output1Ptr, devicePtr, out nint duplPtr) != 0 || duplPtr == 0)
        {
            ReleaseDxgi();
            return false;
        }

        _duplication = new SafeComHandle(duplPtr);
        if (!CreateSmallTextures())
        {
            ReleaseDxgi();
            return false;
        }

        _currentMonitorId = desc.Monitor;
        _monitorRect = desc.DesktopCoordinates;
        _writeSlot = 0;
        _hasBufferedFrame = false;
        return true;
    }

    private bool CreateSmallTextures()
    {
        if (_device is null)
        {
            return false;
        }

        nint devPtr = _device.Pointer;
        var createTex = (delegate* unmanaged[Stdcall]<nint, in Win32CaptureNative.D3d11Texture2DDesc, nint, out nint, int>)(*(nint**)devPtr)[5];
        var gpuDesc = new Win32CaptureNative.D3d11Texture2DDesc
        {
            Width = FrameGeometry.Width,
            Height = FrameGeometry.Height,
            MipLevels = 1,
            ArraySize = 1,
            Format = Win32CaptureNative.DxgiFormatB8G8R8A8Unorm,
            SampleCount = 1,
            Usage = Win32CaptureNative.D3d11UsageDefault,
            BindFlags = Win32CaptureNative.D3d11BindRenderTarget,
        };
        if (createTex(devPtr, in gpuDesc, 0, out nint gpuSmallPtr) != 0 || gpuSmallPtr == 0)
        {
            return false;
        }

        _gpuSmall = new SafeComHandle(gpuSmallPtr);
        Win32CaptureNative.D3d11Texture2DDesc stagingDesc = gpuDesc;
        stagingDesc.Usage = Win32CaptureNative.D3d11UsageStaging;
        stagingDesc.BindFlags = 0;
        stagingDesc.CpuAccessFlags = Win32CaptureNative.D3d11CpuAccessRead;
        if (createTex(devPtr, in stagingDesc, 0, out nint s0Ptr) != 0 || s0Ptr == 0)
        {
            ReleaseRawCom(s0Ptr);
            return false;
        }

        _staging0 = new SafeComHandle(s0Ptr);
        if (createTex(devPtr, in stagingDesc, 0, out nint s1Ptr) != 0 || s1Ptr == 0)
        {
            ReleaseRawCom(s1Ptr);
            return false;
        }

        _staging1 = new SafeComHandle(s1Ptr);
        return true;
    }

    private static void ReleaseRawCom(nint pointer)
    {
        if (pointer != 0)
        {
            _ = Marshal.Release(pointer);
        }
    }

    private void ReleaseDxgi()
    {
        _videoProcessor.Release();
        DisposeCom(ref _staging1);
        DisposeCom(ref _staging0);
        DisposeCom(ref _gpuSmall);
        DisposeCom(ref _duplication);
        DisposeCom(ref _context);
        DisposeCom(ref _device);
        _currentMonitorId = 0;
        _monitorRect = default;
        _lastClientRect = default;
        _writeSlot = 0;
        _hasBufferedFrame = false;
    }
}
