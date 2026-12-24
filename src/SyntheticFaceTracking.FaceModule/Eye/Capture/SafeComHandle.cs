using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed class SafeComHandle : SafeHandleZeroOrMinusOneIsInvalid
{
    public SafeComHandle()
        : base(ownsHandle: true)
    {
    }

    public SafeComHandle(nint pointer)
        : base(ownsHandle: true)
    {
        SetHandle(pointer);
    }

    public nint Pointer => handle;

    protected override bool ReleaseHandle()
    {
        _ = Marshal.Release(handle);
        return true;
    }
}
