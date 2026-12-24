using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class DxgiVideoProcessor : IDisposable
{
    private const uint MaxDesktopDimension = 32768;

    private SafeComHandle? _videoDevice;
    private SafeComHandle? _videoContext;
    private SafeComHandle? _vpEnum;
    private SafeComHandle? _vp;
    private SafeComHandle? _outView;
    private uint _desktopWidth;
    private uint _desktopHeight;
    private ScreenRect _lastVideoSrcRect;

    public bool Initialize(nint devicePtr, nint contextPtr)
    {
        Release();

        Guid iidVidDev = Win32CaptureNative.IidD3d11VideoDevice;
        if (Marshal.QueryInterface(devicePtr, in iidVidDev, out nint vidDevPtr) != 0 || vidDevPtr == 0)
        {
            if (vidDevPtr != 0)
            {
                _ = Marshal.Release(vidDevPtr);
            }

            return false;
        }

        _videoDevice = new SafeComHandle(vidDevPtr);

        Guid iidVidCtx = Win32CaptureNative.IidD3d11VideoContext;
        if (Marshal.QueryInterface(contextPtr, in iidVidCtx, out nint vidCtxPtr) != 0 || vidCtxPtr == 0)
        {
            if (vidCtxPtr != 0)
            {
                _ = Marshal.Release(vidCtxPtr);
            }

            Release();
            return false;
        }

        _videoContext = new SafeComHandle(vidCtxPtr);
        return true;
    }

    public bool Downscale(nint desktopTex, nint gpuSmall, ScreenRect srcRect)
    {
        if (_videoDevice is null || _videoContext is null)
        {
            return false;
        }

        var getDesc = (delegate* unmanaged[Stdcall]<nint, out Win32CaptureNative.D3d11Texture2DDesc, void>)(*(nint**)desktopTex)[10];
        getDesc(desktopTex, out Win32CaptureNative.D3d11Texture2DDesc texDesc);
        if (texDesc.Width is 0 or > MaxDesktopDimension || texDesc.Height is 0 or > MaxDesktopDimension)
        {
            return false;
        }

        if ((texDesc.Width != _desktopWidth || texDesc.Height != _desktopHeight || _vp is null)
            && !Rebuild(gpuSmall, texDesc.Width, texDesc.Height))
        {
            return false;
        }

        if (_vpEnum is null || _vp is null || _outView is null)
        {
            return false;
        }

        var clampedSrc = new ScreenRect(
            Math.Clamp(srcRect.Left, 0, (int)_desktopWidth - 1),
            Math.Clamp(srcRect.Top, 0, (int)_desktopHeight - 1),
            Math.Clamp(srcRect.Right, 1, (int)_desktopWidth),
            Math.Clamp(srcRect.Bottom, 1, (int)_desktopHeight));
        return clampedSrc.Width >= 16 && clampedSrc.Height >= 16 && Blt(desktopTex, clampedSrc);
    }

    public void Release()
    {
        DisposeCom(ref _outView);
        DisposeCom(ref _vp);
        DisposeCom(ref _vpEnum);
        DisposeCom(ref _videoContext);
        DisposeCom(ref _videoDevice);
        _desktopWidth = 0;
        _desktopHeight = 0;
        _lastVideoSrcRect = default;
    }

    public void Dispose() => Release();

    private static void DisposeCom(ref SafeComHandle? handle)
    {
        handle?.Dispose();
        handle = null;
    }

    private bool Blt(nint desktopTex, ScreenRect clampedSrc)
    {
        if (_videoDevice is null || _videoContext is null || _vpEnum is null || _vp is null || _outView is null)
        {
            return false;
        }

        var ivDesc = new Win32CaptureNative.D3d11VideoProcessorInputViewDesc
        {
            FourCc = 0,
            ViewDimension = Win32CaptureNative.D3d11VpivDimensionTexture2D,
            MipSlice = 0,
            ArraySlice = 0,
        };
        nint vidDevPtr = _videoDevice.Pointer;
        var createIv = (delegate* unmanaged[Stdcall]<nint, nint, nint, in Win32CaptureNative.D3d11VideoProcessorInputViewDesc, out nint, int>)(*(nint**)vidDevPtr)[8];
        if (createIv(vidDevPtr, desktopTex, _vpEnum.Pointer, in ivDesc, out nint inViewPtr) != 0 || inViewPtr == 0)
        {
            return false;
        }

        using var inView = new SafeComHandle(inViewPtr);
        nint vidCtxPtr = _videoContext.Pointer;
        if (clampedSrc != _lastVideoSrcRect)
        {
            var setSrcRect = (delegate* unmanaged[Stdcall]<nint, nint, uint, int, in ScreenRect, void>)(*(nint**)vidCtxPtr)[30];
            setSrcRect(vidCtxPtr, _vp.Pointer, 0, 1, in clampedSrc);
            _lastVideoSrcRect = clampedSrc;
        }

        var stream = new Win32CaptureNative.D3d11VideoProcessorStream
        {
            Enable = 1,
            InputSurface = inView.Pointer,
        };
        var vpBlt = (delegate* unmanaged[Stdcall]<nint, nint, nint, uint, uint, in Win32CaptureNative.D3d11VideoProcessorStream, int>)(*(nint**)vidCtxPtr)[53];
        return vpBlt(vidCtxPtr, _vp.Pointer, _outView.Pointer, 0, 1, in stream) == 0;
    }

    private bool Rebuild(nint gpuSmall, uint width, uint height)
    {
        if (_videoDevice is null || _videoContext is null || gpuSmall == 0)
        {
            return false;
        }

        DisposeCom(ref _outView);
        DisposeCom(ref _vp);
        DisposeCom(ref _vpEnum);

        nint vidDevPtr = _videoDevice.Pointer;
        var contentDesc = new Win32CaptureNative.D3d11VideoProcessorContentDesc
        {
            InputFrameFormat = 0,
            InputFrameRateNum = 60,
            InputFrameRateDen = 1,
            InputWidth = width,
            InputHeight = height,
            OutputFrameRateNum = 60,
            OutputFrameRateDen = 1,
            OutputWidth = FrameGeometry.Width,
            OutputHeight = FrameGeometry.Height,
            Usage = 0,
        };
        var createVpEnum = (delegate* unmanaged[Stdcall]<nint, in Win32CaptureNative.D3d11VideoProcessorContentDesc, out nint, int>)(*(nint**)vidDevPtr)[10];
        if (createVpEnum(vidDevPtr, in contentDesc, out nint vpEnumPtr) != 0 || vpEnumPtr == 0)
        {
            return false;
        }

        _vpEnum = new SafeComHandle(vpEnumPtr);
        var createVp = (delegate* unmanaged[Stdcall]<nint, nint, uint, out nint, int>)(*(nint**)vidDevPtr)[4];
        if (createVp(vidDevPtr, vpEnumPtr, 0, out nint vpPtr) != 0 || vpPtr == 0)
        {
            return false;
        }

        _vp = new SafeComHandle(vpPtr);
        var ovDesc = new Win32CaptureNative.D3d11VideoProcessorOutputViewDesc
        {
            ViewDimension = Win32CaptureNative.D3d11VpovDimensionTexture2D,
            MipSlice = 0,
        };
        var createOv = (delegate* unmanaged[Stdcall]<nint, nint, nint, in Win32CaptureNative.D3d11VideoProcessorOutputViewDesc, out nint, int>)(*(nint**)vidDevPtr)[9];
        if (createOv(vidDevPtr, gpuSmall, vpEnumPtr, in ovDesc, out nint outViewPtr) != 0 || outViewPtr == 0)
        {
            return false;
        }

        _outView = new SafeComHandle(outViewPtr);
        var dstRect = new ScreenRect(0, 0, FrameGeometry.Width, FrameGeometry.Height);
        nint vidCtxPtr = _videoContext.Pointer;
        var setDstRect = (delegate* unmanaged[Stdcall]<nint, nint, uint, int, in ScreenRect, void>)(*(nint**)vidCtxPtr)[31];
        setDstRect(vidCtxPtr, vpPtr, 0, 1, in dstRect);

        _desktopWidth = width;
        _desktopHeight = height;
        _lastVideoSrcRect = default;
        return true;
    }
}
