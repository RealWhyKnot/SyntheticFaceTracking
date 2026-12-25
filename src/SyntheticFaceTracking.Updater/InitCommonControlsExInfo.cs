using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

[StructLayout(LayoutKind.Sequential)]
internal struct InitCommonControlsExInfo
{
    public uint Size;
    public uint Controls;
}
