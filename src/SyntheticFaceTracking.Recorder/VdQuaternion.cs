using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

[StructLayout(LayoutKind.Sequential)]
internal struct VdQuaternion
{
    public float ComponentX;
    public float ComponentY;
    public float ComponentZ;
    public float ComponentW;
}
