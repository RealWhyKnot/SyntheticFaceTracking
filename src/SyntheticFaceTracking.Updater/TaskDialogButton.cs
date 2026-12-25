using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal struct TaskDialogButton
{
    public int ButtonId;
    public nint Text;
}
