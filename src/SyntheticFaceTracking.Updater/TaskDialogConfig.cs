using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

[StructLayout(LayoutKind.Sequential, Pack = 1)]
internal unsafe struct TaskDialogConfig
{
    public uint Size;
    public nint ParentWindow;
    public nint Instance;
    public uint Flags;
    public uint CommonButtons;
    public nint WindowTitle;
    public nint MainIcon;
    public nint MainInstruction;
    public nint Content;
    public uint ButtonCount;
    public nint Buttons;
    public int DefaultButton;
    public uint RadioButtonCount;
    public nint RadioButtons;
    public int DefaultRadioButton;
    public nint VerificationText;
    public nint ExpandedInformation;
    public nint ExpandedControlText;
    public nint CollapsedControlText;
    public nint FooterIcon;
    public nint Footer;
    public delegate* unmanaged[Stdcall]<nint, uint, nuint, nint, nint, int> Callback;
    public nint CallbackData;
    public uint Width;
}
