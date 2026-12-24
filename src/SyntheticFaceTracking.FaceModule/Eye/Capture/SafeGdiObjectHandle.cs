using Microsoft.Win32.SafeHandles;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed class SafeGdiObjectHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public SafeGdiObjectHandle()
        : base(ownsHandle: true)
    {
    }

    public SafeGdiObjectHandle(nint obj)
        : base(ownsHandle: true)
    {
        SetHandle(obj);
    }

    public nint Pointer => handle;

    protected override bool ReleaseHandle() => Win32CaptureNative.DeleteObject(handle);
}
