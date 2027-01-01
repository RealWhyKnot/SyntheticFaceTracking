using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal static unsafe partial class VrViewTaskDialogNative
{
    public const uint ActCtxFlagAssemblyDirectoryValid = 0x004;
    public const uint ActCtxFlagResourceNameValid = 0x008;
    public const nint InvalidHandleValue = -1;
    public const nint Shell32ComCtlManifestResourceId = 124;

    public const uint IccStandardClasses = 0x00004000;
    public const uint TdfAllowDialogCancellation = 0x0008;
    public const uint TdfSizeToContent = 0x01000000;
    public const nint TdWarningIcon = 0xFFFF;

    public const int IdCancel = 2;
    public const uint TdnCreated = 0;
    public const uint TdnDestroyed = 5;
    public const uint TdmClickButton = 0x0400 + 102;

    [StructLayout(LayoutKind.Sequential)]
    public struct ActCtx
    {
        public uint Size;
        public uint Flags;
        public nint Source;
        public ushort ProcessorArchitecture;
        public ushort LangId;
        public nint AssemblyDirectory;
        public nint ResourceName;
        public nint ApplicationName;
        public nint ModuleHandle;
    }

    [StructLayout(LayoutKind.Sequential)]
    public struct InitCommonControlsExInfo
    {
        public uint Size;
        public uint Controls;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct TaskDialogButton
    {
        public int ButtonId;
        public nint Text;
    }

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    public struct TaskDialogConfig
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

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", EntryPoint = "CreateActCtxW", SetLastError = true)]
    public static partial nint CreateActCtx(in ActCtx actCtx);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool ActivateActCtx(nint actCtx, out nuint cookie);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DeactivateActCtx(uint flags, nuint cookie);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll")]
    public static partial void ReleaseActCtx(nint actCtx);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", EntryPoint = "LoadLibraryW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    public static partial nint LoadLibrary(string fileName);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool FreeLibrary(nint moduleHandle);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("user32.dll", EntryPoint = "PostMessageW", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool PostMessage(nint windowHandle, uint message, nuint wParam, nint lParam);

    public static bool TryAcquireComCtl32V6(
        out nint actCtxHandle,
        out nuint activationCookie,
        out nint comctlHandle,
        out delegate* unmanaged[Stdcall]<InitCommonControlsExInfo*, int> initCommonControlsEx,
        out delegate* unmanaged[Stdcall]<TaskDialogConfig*, out int, out int, out int, int> taskDialogIndirect)
    {
        actCtxHandle = 0;
        activationCookie = 0;
        comctlHandle = 0;
        initCommonControlsEx = null;
        taskDialogIndirect = null;

        string systemDir = Environment.SystemDirectory;
        if (string.IsNullOrEmpty(systemDir))
        {
            return false;
        }

        string shell32Path = Path.Combine(systemDir, "shell32.dll");
        fixed (char* sourcePtr = shell32Path)
        fixed (char* dirPtr = systemDir)
        {
            var actCtx = new ActCtx
            {
                Size = (uint)sizeof(ActCtx),
                Flags = ActCtxFlagAssemblyDirectoryValid | ActCtxFlagResourceNameValid,
                Source = (nint)sourcePtr,
                AssemblyDirectory = (nint)dirPtr,
                ResourceName = Shell32ComCtlManifestResourceId,
            };
            actCtxHandle = CreateActCtx(in actCtx);
        }

        if (actCtxHandle is 0 or InvalidHandleValue)
        {
            actCtxHandle = 0;
            return false;
        }

        if (!ActivateActCtx(actCtxHandle, out activationCookie))
        {
            ReleaseActCtx(actCtxHandle);
            actCtxHandle = 0;
            return false;
        }

        comctlHandle = LoadLibrary("comctl32.dll");
        if (comctlHandle == 0
            || !NativeLibrary.TryGetExport(comctlHandle, "InitCommonControlsEx", out nint initPtr)
            || !NativeLibrary.TryGetExport(comctlHandle, "TaskDialogIndirect", out nint dialogPtr))
        {
            ReleaseComCtl32V6(actCtxHandle, activationCookie, comctlHandle);
            actCtxHandle = 0;
            activationCookie = 0;
            comctlHandle = 0;
            return false;
        }

        initCommonControlsEx = (delegate* unmanaged[Stdcall]<InitCommonControlsExInfo*, int>)initPtr;
        taskDialogIndirect = (delegate* unmanaged[Stdcall]<TaskDialogConfig*, out int, out int, out int, int>)dialogPtr;
        return true;
    }

    public static void ReleaseComCtl32V6(nint actCtxHandle, nuint activationCookie, nint comctlHandle)
    {
        if (comctlHandle != 0)
        {
            _ = FreeLibrary(comctlHandle);
        }

        if (actCtxHandle != 0)
        {
            _ = DeactivateActCtx(0, activationCookie);
            ReleaseActCtx(actCtxHandle);
        }
    }

    public static bool ProbeTaskDialogExport()
    {
        if (!TryAcquireComCtl32V6(
                out nint actCtx,
                out nuint cookie,
                out nint comctl,
                out _,
                out delegate* unmanaged[Stdcall]<TaskDialogConfig*, out int, out int, out int, int> dialogPtr))
        {
            return false;
        }

        try
        {
            return dialogPtr != null;
        }
        finally
        {
            ReleaseComCtl32V6(actCtx, cookie, comctl);
        }
    }
}
