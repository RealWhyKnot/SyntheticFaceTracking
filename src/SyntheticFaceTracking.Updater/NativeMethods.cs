using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

internal static partial class NativeMethods
{
    public const uint AttachParentProcess = 0xFFFFFFFF;
    public const uint InvalidFileAttributes = 0xFFFFFFFF;
    public const uint IccStandardClasses = 0x00004000;
    public const uint IccProgressClass = 0x00000020;

    public const uint TdfEnableHyperlinks = 0x0001;
    public const uint TdfUseHiconMain = 0x0002;
    public const uint TdfAllowDialogCancellation = 0x0008;
    public const uint TdfUseCommandLinks = 0x0010;
    public const uint TdfShowProgressBar = 0x0200;
    public const uint TdfShowMarqueeProgressBar = 0x0400;
    public const uint TdfCallbackTimer = 0x0800;
    public const uint TdfPositionRelativeToWindow = 0x1000;
    public const uint TdfSizeToContent = 0x01000000;

    public const uint TdcbfOkButton = 0x0001;
    public const uint TdcbfCancelButton = 0x0008;
    public const uint TdcbfCloseButton = 0x0020;

    public const int IdOk = 1;
    public const int IdCancel = 2;
    public const int IdClose = 8;

    public const uint TdnCreated = 0;
    public const uint TdnNavigated = 1;
    public const uint TdnButtonClicked = 2;
    public const uint TdnHyperlinkClicked = 3;
    public const uint TdnTimer = 4;
    public const uint TdnDestroyed = 5;

    public const uint WmUser = 0x0400;
    public const uint TdmNavigatePage = WmUser + 101;
    public const uint TdmClickButton = WmUser + 102;
    public const uint TdmSetMarqueeProgressBar = WmUser + 103;
    public const uint TdmSetProgressBarRange = WmUser + 105;
    public const uint TdmSetProgressBarPos = WmUser + 106;
    public const uint TdmSetProgressBarMarquee = WmUser + 107;
    public const uint TdmUpdateElementText = WmUser + 114;

    public const nuint TdeContent = 0;
    public const nuint TdeMainInstruction = 3;

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool AttachConsole(uint processId);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", EntryPoint = "GetFileAttributesW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    public static partial uint GetFileAttributes(string fileName);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("kernel32.dll", EntryPoint = "DeleteFileW", SetLastError = true, StringMarshalling = StringMarshalling.Utf16)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DeleteFile(string fileName);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("comctl32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool InitCommonControlsEx(ref InitCommonControlsExInfo info);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("comctl32.dll")]
    public static partial int TaskDialogIndirect(
        ref TaskDialogConfig config,
        out int button,
        out int radioButton,
        [MarshalAs(UnmanagedType.Bool)] out bool verificationChecked);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("user32.dll", EntryPoint = "SendMessageW")]
    public static partial nint SendMessage(nint windowHandle, uint message, nuint wParam, nint lParam);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("shell32.dll", EntryPoint = "ExtractIconExW", StringMarshalling = StringMarshalling.Utf16)]
    public static partial uint ExtractIconEx(
        string filePath,
        int iconIndex,
        out nint largeIcon,
        out nint smallIcon,
        uint iconCount);

    [DefaultDllImportSearchPaths(DllImportSearchPath.System32)]
    [LibraryImport("user32.dll", SetLastError = true)]
    [return: MarshalAs(UnmanagedType.Bool)]
    public static partial bool DestroyIcon(nint iconHandle);
}
