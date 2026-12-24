using Microsoft.Win32.SafeHandles;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed class SafeGdiDcHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public SafeGdiDcHandle()
        : base(ownsHandle: true)
    {
    }

    public SafeGdiDcHandle(nint hdc)
        : base(ownsHandle: true)
    {
        SetHandle(hdc);
    }

    public nint Pointer => handle;

    protected override bool ReleaseHandle() => Win32CaptureNative.DeleteDC(handle);
}
