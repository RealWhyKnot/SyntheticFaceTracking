using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

internal sealed unsafe class TaskDialogNativeBlock : IDisposable
{
    private readonly List<nint> _allocations = [];
    private bool _disposed;

    public TaskDialogConfig Config;

    public TaskDialogNativeBlock(
        TaskDialogPage page,
        nint iconHandle,
        delegate* unmanaged[Stdcall]<nint, uint, nuint, nint, nint, int> callback,
        nint callbackData)
    {
        Config = new TaskDialogConfig
        {
            Size = (uint)sizeof(TaskDialogConfig),
            Flags = BuildFlags(page, iconHandle),
            CommonButtons = page.CommonButtons,
            WindowTitle = AllocString(page.Title),
            MainIcon = iconHandle,
            MainInstruction = AllocString(page.MainInstruction),
            Content = AllocString(page.Content),
            ButtonCount = (uint)page.Buttons.Count,
            Buttons = AllocButtons(page.Buttons),
            DefaultButton = page.DefaultButton,
            ExpandedInformation = AllocOptionalString(page.ExpandedInformation),
            ExpandedControlText = page.ExpandedInformation is not null ? AllocString("Hide details") : 0,
            CollapsedControlText = page.ExpandedInformation is not null ? AllocString("Show details") : 0,
            Footer = AllocOptionalString(page.Footer),
            Callback = callback,
            CallbackData = callbackData,
            Width = 240,
        };
    }

    public void Dispose()
    {
        if (_disposed)
        {
            return;
        }

        _disposed = true;
        foreach (nint pointer in _allocations)
        {
            Marshal.FreeHGlobal(pointer);
        }

        _allocations.Clear();
    }

    private static uint BuildFlags(TaskDialogPage page, nint iconHandle)
    {
        uint flags = NativeMethods.TdfAllowDialogCancellation
            | NativeMethods.TdfCallbackTimer
            | NativeMethods.TdfEnableHyperlinks
            | NativeMethods.TdfSizeToContent;
        if (iconHandle != 0)
        {
            flags |= NativeMethods.TdfUseHiconMain;
        }

        if (page.UseCommandLinks && page.Buttons.Count > 0)
        {
            flags |= NativeMethods.TdfUseCommandLinks;
        }

        if (page.MarqueeProgressBar)
        {
            flags |= NativeMethods.TdfShowMarqueeProgressBar;
        }
        else if (page.ShowProgressBar)
        {
            flags |= NativeMethods.TdfShowProgressBar;
        }

        return flags;
    }

    private nint AllocButtons(IReadOnlyList<TaskDialogPageButton> buttons)
    {
        if (buttons.Count == 0)
        {
            return 0;
        }

        nint pointer = Marshal.AllocHGlobal(sizeof(TaskDialogButton) * buttons.Count);
        _allocations.Add(pointer);
        var array = (TaskDialogButton*)pointer;
        for (int index = 0; index < buttons.Count; index++)
        {
            array[index] = new TaskDialogButton
            {
                ButtonId = buttons[index].Id,
                Text = AllocString(buttons[index].Label),
            };
        }

        return pointer;
    }

    private nint AllocString(string text)
    {
        nint pointer = Marshal.StringToHGlobalUni(text);
        _allocations.Add(pointer);
        return pointer;
    }

    private nint AllocOptionalString(string? text) =>
        string.IsNullOrWhiteSpace(text) ? 0 : AllocString(text);
}
