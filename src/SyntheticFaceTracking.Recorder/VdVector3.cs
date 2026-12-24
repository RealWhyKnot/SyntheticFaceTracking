using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

[StructLayout(LayoutKind.Sequential)]
internal struct VdVector3
{
    public float ComponentX;
    public float ComponentY;
    public float ComponentZ;
}
