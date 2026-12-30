namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class WgcFrameCapture : IDisposable
{
    private const string CaptureItemClass = "Windows.Graphics.Capture.GraphicsCaptureItem";
    private const string FramePoolClass = "Windows.Graphics.Capture.Direct3D11CaptureFramePool";
    private const int FramePoolBuffers = 2;
    private const int MaxDrainIterations = 4;
    private const int MinCaptureDimension = WgcWinRtInterop.MinCaptureDimension;
    private const int MaxCaptureDimension = 16384;
    private static readonly TimeSpan FirstFrameGrace = TimeSpan.FromMilliseconds(750);

    private readonly DxgiVideoProcessor _videoProcessor = new();
    private readonly TimeProvider _time;

    private SafeComHandle? _device;
    private SafeComHandle? _context;
    private SafeComHandle? _direct3dDevice;
    private SafeComHandle? _gpuSmall;
    private SafeComHandle? _staging;
    private SafeComHandle? _item;
    private SafeComHandle? _framePool;
    private SafeComHandle? _session;
    private nint _capturedHwnd;
    private Win32CaptureNative.SizeInt32 _poolSize;
    private long _sessionStartedAt;
    private bool _hasDeliveredFrame;
    private int _roInitThreadId;

    public WgcFrameCapture(TimeProvider time)
    {
        _time = time;
    }

    public CaptureStatus TryCapture(TargetWindowInfo target, Span<byte> lumaBuffer, Span<float> rgbBuffer)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lumaBuffer.Length, FrameGeometry.PixelCount, nameof(lumaBuffer));

        if (!EnsureSession(target.Handle) || _framePool is null)
        {
            Release();
            return CaptureStatus.Faulted;
        }

        nint framePtr = DrainNewestFramePointer(out bool faulted);
        if (faulted)
        {
            WgcWinRtInterop.CloseAndReleaseRaw(framePtr);
            Release();
            return CaptureStatus.Faulted;
        }

        if (framePtr == 0)
        {
            if (!_hasDeliveredFrame && _time.GetElapsedTime(_sessionStartedAt, _time.GetTimestamp()) >= FirstFrameGrace)
            {
                Release();
                return CaptureStatus.Faulted;
            }

            return CaptureStatus.Unchanged;
        }

        using var newestFrame = new SafeComHandle(framePtr);
        try
        {
            CaptureStatus status = ProcessFrame(newestFrame.Pointer, target, lumaBuffer, rgbBuffer);
            if (status == CaptureStatus.Faulted)
            {
                Release();
            }
            else if (status == CaptureStatus.Captured)
            {
                _hasDeliveredFrame = true;
            }

            return status;
        }
        finally
        {
            WgcWinRtInterop.CloseComPointer(newestFrame.Pointer);
        }
    }

    public void Release()
    {
        WgcWinRtInterop.CloseAndDispose(ref _session);
        WgcWinRtInterop.CloseAndDispose(ref _framePool);
        WgcWinRtInterop.DisposeCom(ref _item);
        WgcWinRtInterop.DisposeCom(ref _direct3dDevice);
        _videoProcessor.Release();
        WgcWinRtInterop.DisposeCom(ref _staging);
        WgcWinRtInterop.DisposeCom(ref _gpuSmall);
        WgcWinRtInterop.DisposeCom(ref _context);
        WgcWinRtInterop.DisposeCom(ref _device);
        _capturedHwnd = 0;
        _poolSize = default;
        _sessionStartedAt = 0;
        _hasDeliveredFrame = false;
    }

    public void Dispose()
    {
        Release();
        _videoProcessor.Dispose();
        if (_roInitThreadId != 0 && _roInitThreadId == Environment.CurrentManagedThreadId)
        {
            _roInitThreadId = 0;
            Win32CaptureNative.RoUninitialize();
        }
    }

    internal bool ProbeWinRtInterop()
    {
        try
        {
            if (!EnsureWinRtInitialized() || !EnsureDevice())
            {
                return false;
            }

            using SafeComHandle? itemInterop = WgcWinRtInterop.TryGetActivationFactory(
                CaptureItemClass,
                in Win32CaptureNative.IidGraphicsCaptureItemInterop);
            using SafeComHandle? poolStatics = WgcWinRtInterop.TryGetActivationFactory(
                FramePoolClass,
                in Win32CaptureNative.IidDirect3D11CaptureFramePoolStatics2);
            return itemInterop is not null && poolStatics is not null;
        }
        finally
        {
            Release();
        }
    }

    internal static ScreenRect ComputeClientCrop(
        ScreenRect windowBounds,
        ScreenRect clientRect,
        int contentWidth,
        int contentHeight) =>
        WgcWinRtInterop.ComputeClientCrop(windowBounds, clientRect, contentWidth, contentHeight);

    private bool EnsureSession(nint hwnd)
    {
        if (_session is not null && _capturedHwnd == hwnd)
        {
            return true;
        }

        Release();
        if (!EnsureWinRtInitialized() || !EnsureDevice() || !CreateCaptureSession(hwnd))
        {
            Release();
            return false;
        }

        _capturedHwnd = hwnd;
        _sessionStartedAt = _time.GetTimestamp();
        _hasDeliveredFrame = false;
        return true;
    }

    private bool EnsureWinRtInitialized()
    {
        if (_roInitThreadId != 0)
        {
            return true;
        }

        int hr = Win32CaptureNative.RoInitialize(Win32CaptureNative.RoInitMultithreaded);
        if (hr is 0 or 1)
        {
            _roInitThreadId = Environment.CurrentManagedThreadId;
            return true;
        }

        return hr == Win32CaptureNative.RpcEChangedMode;
    }

    private bool EnsureDevice()
    {
        int hr = Win32CaptureNative.D3D11CreateDevice(
            0,
            Win32CaptureNative.D3dDriverTypeHardware,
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
            WgcWinRtInterop.ReleaseRawCom(devicePtr);
            WgcWinRtInterop.ReleaseRawCom(contextPtr);
            return false;
        }

        _device = new SafeComHandle(devicePtr);
        _context = new SafeComHandle(contextPtr);
        if (!_videoProcessor.Initialize(devicePtr, contextPtr))
        {
            return false;
        }

        _direct3dDevice = WgcWinRtInterop.CreateDirect3DDevice(devicePtr);
        return _direct3dDevice is not null && CreateSmallTextures(devicePtr);
    }

    private bool CreateSmallTextures(nint devPtr)
    {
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
            WgcWinRtInterop.ReleaseRawCom(gpuSmallPtr);
            return false;
        }

        _gpuSmall = new SafeComHandle(gpuSmallPtr);
        Win32CaptureNative.D3d11Texture2DDesc stagingDesc = gpuDesc;
        stagingDesc.Usage = Win32CaptureNative.D3d11UsageStaging;
        stagingDesc.BindFlags = 0;
        stagingDesc.CpuAccessFlags = Win32CaptureNative.D3d11CpuAccessRead;
        if (createTex(devPtr, in stagingDesc, 0, out nint stagingPtr) != 0 || stagingPtr == 0)
        {
            WgcWinRtInterop.ReleaseRawCom(stagingPtr);
            return false;
        }

        _staging = new SafeComHandle(stagingPtr);
        return true;
    }

    private bool CreateCaptureSession(nint hwnd)
    {
        if (_direct3dDevice is null || !CreateCaptureItem(hwnd, out Win32CaptureNative.SizeInt32 size) || _item is null)
        {
            return false;
        }

        using SafeComHandle? statics = WgcWinRtInterop.TryGetActivationFactory(
            FramePoolClass,
            in Win32CaptureNative.IidDirect3D11CaptureFramePoolStatics2);
        if (statics is null)
        {
            return false;
        }

        nint staticsPtr = statics.Pointer;
        var createFreeThreaded = (delegate* unmanaged[Stdcall]<nint, nint, int, int, Win32CaptureNative.SizeInt32, out nint, int>)(*(nint**)staticsPtr)[6];
        int hr = createFreeThreaded(
            staticsPtr,
            _direct3dDevice.Pointer,
            Win32CaptureNative.DirectXPixelFormatB8G8R8A8UIntNormalized,
            FramePoolBuffers,
            size,
            out nint poolPtr);
        if (hr != 0 || poolPtr == 0)
        {
            WgcWinRtInterop.ReleaseRawCom(poolPtr);
            return false;
        }

        _framePool = new SafeComHandle(poolPtr);
        _poolSize = size;
        return StartConfiguredSession();
    }

    private bool CreateCaptureItem(nint hwnd, out Win32CaptureNative.SizeInt32 size)
    {
        size = default;
        using SafeComHandle? interop = WgcWinRtInterop.TryGetActivationFactory(
            CaptureItemClass,
            in Win32CaptureNative.IidGraphicsCaptureItemInterop);
        if (interop is null)
        {
            return false;
        }

        nint interopPtr = interop.Pointer;
        Guid iidItem = Win32CaptureNative.IidGraphicsCaptureItem;
        var createForWindow = (delegate* unmanaged[Stdcall]<nint, nint, in Guid, out nint, int>)(*(nint**)interopPtr)[3];
        if (createForWindow(interopPtr, hwnd, in iidItem, out nint itemPtr) != 0 || itemPtr == 0)
        {
            WgcWinRtInterop.ReleaseRawCom(itemPtr);
            return false;
        }

        _item = new SafeComHandle(itemPtr);
        var getSize = (delegate* unmanaged[Stdcall]<nint, out Win32CaptureNative.SizeInt32, int>)(*(nint**)itemPtr)[7];
        return getSize(itemPtr, out size) == 0
            && size.Width is >= MinCaptureDimension and <= MaxCaptureDimension
            && size.Height is >= MinCaptureDimension and <= MaxCaptureDimension;
    }

    private bool StartConfiguredSession()
    {
        if (_framePool is null || _item is null)
        {
            return false;
        }

        nint poolPtr = _framePool.Pointer;
        var createSession = (delegate* unmanaged[Stdcall]<nint, nint, out nint, int>)(*(nint**)poolPtr)[10];
        if (createSession(poolPtr, _item.Pointer, out nint sessionPtr) != 0 || sessionPtr == 0)
        {
            WgcWinRtInterop.ReleaseRawCom(sessionPtr);
            return false;
        }

        _session = new SafeComHandle(sessionPtr);
        if (!WgcWinRtInterop.TryDisableCursorCapture(sessionPtr))
        {
            return false;
        }

        WgcWinRtInterop.TryDisableCaptureBorder(sessionPtr);
        var startCapture = (delegate* unmanaged[Stdcall]<nint, int>)(*(nint**)sessionPtr)[6];
        return startCapture(sessionPtr) == 0;
    }

    private nint DrainNewestFramePointer(out bool faulted)
    {
        faulted = false;
        if (_framePool is null)
        {
            faulted = true;
            return 0;
        }

        nint poolPtr = _framePool.Pointer;
        var tryGetNext = (delegate* unmanaged[Stdcall]<nint, out nint, int>)(*(nint**)poolPtr)[7];
        nint newest = 0;

        for (int iteration = 0; iteration < MaxDrainIterations; iteration++)
        {
            int hr = tryGetNext(poolPtr, out nint framePtr);
            if (hr != 0)
            {
                WgcWinRtInterop.ReleaseRawCom(framePtr);
                WgcWinRtInterop.CloseAndReleaseRaw(newest);
                faulted = true;
                return 0;
            }

            if (framePtr == 0)
            {
                break;
            }

            WgcWinRtInterop.CloseAndReleaseRaw(newest);
            newest = framePtr;
        }

        return newest;
    }

    private CaptureStatus ProcessFrame(
        nint framePtr,
        TargetWindowInfo target,
        Span<byte> lumaBuffer,
        Span<float> rgbBuffer)
    {
        if (_context is null || _gpuSmall is null || _staging is null)
        {
            return CaptureStatus.Faulted;
        }

        var getContentSize = (delegate* unmanaged[Stdcall]<nint, out Win32CaptureNative.SizeInt32, int>)(*(nint**)framePtr)[8];
        if (getContentSize(framePtr, out Win32CaptureNative.SizeInt32 contentSize) != 0
            || contentSize.Width < MinCaptureDimension
            || contentSize.Height < MinCaptureDimension)
        {
            return CaptureStatus.Faulted;
        }

        if (contentSize.Width != _poolSize.Width || contentSize.Height != _poolSize.Height)
        {
            RecreateFramePool(contentSize);
        }

        using SafeComHandle? texture = WgcWinRtInterop.ExtractFrameTexture(framePtr);
        if (texture is null)
        {
            return CaptureStatus.Faulted;
        }

        ScreenRect windowBounds = WgcWinRtInterop.ReadWindowBounds(target.Handle);
        ScreenRect srcRect = WgcWinRtInterop.ComputeClientCrop(
            windowBounds,
            target.ClientRect,
            contentSize.Width,
            contentSize.Height);
        if (!_videoProcessor.Downscale(texture.Pointer, _gpuSmall.Pointer, srcRect))
        {
            return CaptureStatus.Faulted;
        }

        nint ctxPtr = _context.Pointer;
        var copyRes = (delegate* unmanaged[Stdcall]<nint, nint, nint, void>)(*(nint**)ctxPtr)[47];
        copyRes(ctxPtr, _staging.Pointer, _gpuSmall.Pointer);
        return ReadStagingToBuffers(_staging.Pointer, lumaBuffer, rgbBuffer)
            ? CaptureStatus.Captured
            : CaptureStatus.Faulted;
    }

    private void RecreateFramePool(Win32CaptureNative.SizeInt32 nextSize)
    {
        if (_framePool is null || _direct3dDevice is null)
        {
            return;
        }

        if (nextSize.Width > MaxCaptureDimension || nextSize.Height > MaxCaptureDimension)
        {
            return;
        }

        nint poolPtr = _framePool.Pointer;
        var recreate = (delegate* unmanaged[Stdcall]<nint, nint, int, int, Win32CaptureNative.SizeInt32, int>)(*(nint**)poolPtr)[6];
        if (recreate(
                poolPtr,
                _direct3dDevice.Pointer,
                Win32CaptureNative.DirectXPixelFormatB8G8R8A8UIntNormalized,
                FramePoolBuffers,
                nextSize) == 0)
        {
            _poolSize = nextSize;
        }
    }

    private bool ReadStagingToBuffers(nint stagingTex, Span<byte> lumaBuffer, Span<float> rgbBuffer)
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

            BgraLumaConverter.ConvertToLumaAndRgb((byte*)mapped.Data, (int)mapped.RowPitch, lumaBuffer, rgbBuffer);
            return true;
        }
        finally
        {
            var unmapTex = (delegate* unmanaged[Stdcall]<nint, nint, uint, void>)(*(nint**)ctxPtr)[15];
            unmapTex(ctxPtr, stagingTex, 0);
        }
    }
}
