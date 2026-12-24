using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

[StructLayout(LayoutKind.Sequential)]
internal struct VdPose
{
    public VdQuaternion Orientation;
    public VdVector3 Position;
}
