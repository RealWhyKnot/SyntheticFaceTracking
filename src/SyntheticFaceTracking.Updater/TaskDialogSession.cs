using System.ComponentModel;
using System.Diagnostics;
using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Updater;

internal sealed class TaskDialogSession : IDisposable
{
    private readonly Lock _sync = new();
    private nint _largeIcon;
    private nint _smallIcon;
    private TaskDialogPage _currentPage;
    private TaskDialogNativeBlock? _activeBlock;
    private TaskDialogPage? _pendingPage;
    private int _pendingProgressPercent = -1;
    private string? _pendingInstruction;
    private string? _pendingContent;
    private bool _pendingClose;
    private bool _closingProgrammatically;
    private bool _destroyed;
    private CancellationTokenSource? _pageCts;
    private GCHandle _selfHandle;

    public TaskDialogSession(TaskDialogPage initialPage)
    {
        _currentPage = initialPage;
    }

    public unsafe int Show()
    {
        var controls = new InitCommonControlsExInfo
        {
            Size = (uint)sizeof(InitCommonControlsExInfo),
            Controls = NativeMethods.IccStandardClasses | NativeMethods.IccProgressClass,
        };
        _ = NativeMethods.InitCommonControlsEx(ref controls);

        LoadApplicationIcon();
        _selfHandle = GCHandle.Alloc(this);
        try
        {
            _activeBlock = new TaskDialogNativeBlock(
                _currentPage,
                _largeIcon,
                &CallbackEntry,
                GCHandle.ToIntPtr(_selfHandle));
            int hr = NativeMethods.TaskDialogIndirect(
                ref _activeBlock.Config,
                out int button,
                out _,
                out _);
            if (hr < 0)
            {
                Marshal.ThrowExceptionForHR(hr);
            }

            return button;
        }
        finally
        {
            CancelCurrentWork();
            _activeBlock?.Dispose();
            _activeBlock = null;
            if (_selfHandle.IsAllocated)
            {
                _selfHandle.Free();
            }

            DestroyApplicationIcon();
        }
    }

    public void NavigateTo(TaskDialogPage nextPage)
    {
        lock (_sync)
        {
            if (_destroyed)
            {
                return;
            }

            _pendingPage = nextPage;
            _pendingProgressPercent = -1;
            _pendingInstruction = null;
            _pendingContent = null;
        }
    }

    public void UpdateProgress(int percent, string? content = null, string? instruction = null)
    {
        lock (_sync)
        {
            if (_destroyed || _pendingPage is not null)
            {
                return;
            }

            _pendingProgressPercent = Math.Clamp(percent, 0, 100);
            if (content is not null)
            {
                _pendingContent = content;
            }

            if (instruction is not null)
            {
                _pendingInstruction = instruction;
            }
        }
    }

    public void UpdateText(string? content = null, string? instruction = null)
    {
        lock (_sync)
        {
            if (_destroyed || _pendingPage is not null)
            {
                return;
            }

            if (content is not null)
            {
                _pendingContent = content;
            }

            if (instruction is not null)
            {
                _pendingInstruction = instruction;
            }
        }
    }

    public void RequestClose()
    {
        lock (_sync)
        {
            if (_destroyed)
            {
                return;
            }

            _pendingClose = true;
        }
    }

    public void Dispose()
    {
        CancelCurrentWork();
        _activeBlock?.Dispose();
        _activeBlock = null;
        DestroyApplicationIcon();
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvStdcall)])]
    private static int CallbackEntry(nint hwnd, uint notification, nuint wParam, nint lParam, nint callbackData)
    {
        if (callbackData == 0)
        {
            return 0;
        }

        var handle = GCHandle.FromIntPtr(callbackData);
        return handle.Target is TaskDialogSession session
            ? session.OnCallback(hwnd, notification, wParam, lParam)
            : 0;
    }

    private int OnCallback(nint hwnd, uint notification, nuint wParam, nint lParam)
    {
        switch (notification)
        {
            case NativeMethods.TdnCreated:
            case NativeMethods.TdnNavigated:
                OnPageEntered(hwnd);
                return 0;

            case NativeMethods.TdnTimer:
                ProcessPendingUiUpdates(hwnd);
                return 0;

            case NativeMethods.TdnButtonClicked:
                return OnButtonClicked(hwnd, (int)wParam);

            case NativeMethods.TdnHyperlinkClicked:
                OnHyperlinkClicked(lParam);
                return 0;

            case NativeMethods.TdnDestroyed:
                lock (_sync)
                {
                    _destroyed = true;
                }

                CancelCurrentWork();
                return 0;

            default:
                return 0;
        }
    }

    private void OnPageEntered(nint hwnd)
    {
        TaskDialogPage page;
        lock (_sync)
        {
            page = _currentPage;
        }

        if (page.MarqueeProgressBar)
        {
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmSetProgressBarMarquee, 1, 30);
        }
        else if (page.ShowProgressBar)
        {
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmSetProgressBarRange, 0, 100 << 16);
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmSetProgressBarPos, 0, 0);
        }

        if (page.OnEnteredAsync is null)
        {
            return;
        }

        CancelCurrentWork();
        var cts = new CancellationTokenSource();
        lock (_sync)
        {
            if (_destroyed)
            {
                cts.Dispose();
                return;
            }

            _pageCts = cts;
        }

        Func<CancellationToken, Task> work = page.OnEnteredAsync;
        _ = Task.Run(() => RunPageWorkAsync(work, cts.Token), CancellationToken.None);
    }

    private static async Task RunPageWorkAsync(Func<CancellationToken, Task> work, CancellationToken cancellationToken)
    {
        try
        {
            await work(cancellationToken);
        }
        catch (OperationCanceledException)
        {
            Trace.WriteLine("Updater background task canceled.");
        }
    }

    private int OnButtonClicked(nint hwnd, int buttonId)
    {
        bool programmatic;
        TaskDialogPage page;
        lock (_sync)
        {
            programmatic = _closingProgrammatically;
            page = _currentPage;
        }

        if (programmatic)
        {
            return 0;
        }

        if (page.OnButtonClicked is not null && page.OnButtonClicked(buttonId))
        {
            ProcessPendingUiUpdates(hwnd);
            return 1;
        }

        CancelCurrentWork();
        return 0;
    }

    private void ProcessPendingUiUpdates(nint hwnd)
    {
        (bool closeNow, TaskDialogPage? nextPage, int progressPercent, string? instruction, string? content) = DrainPendingUpdates();
        if (closeNow)
        {
            CancelCurrentWork();
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmClickButton, NativeMethods.IdCancel, 0);
            return;
        }

        if (nextPage is not null)
        {
            ApplyNavigation(hwnd, nextPage);
            return;
        }

        if (progressPercent >= 0)
        {
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmSetProgressBarPos, (nuint)progressPercent, 0);
        }

        if (instruction is not null)
        {
            SendElementText(hwnd, NativeMethods.TdeMainInstruction, instruction);
        }

        if (content is not null)
        {
            SendElementText(hwnd, NativeMethods.TdeContent, content);
        }
    }

    private (bool CloseNow, TaskDialogPage? NextPage, int ProgressPercent, string? Instruction, string? Content) DrainPendingUpdates()
    {
        lock (_sync)
        {
            bool closeNow = _pendingClose;
            _pendingClose = false;
            TaskDialogPage? nextPage = _pendingPage;
            _pendingPage = null;
            int progressPercent = _pendingProgressPercent;
            _pendingProgressPercent = -1;
            string? instruction = _pendingInstruction;
            _pendingInstruction = null;
            string? content = _pendingContent;
            _pendingContent = null;
            if (closeNow)
            {
                _closingProgrammatically = true;
            }

            return (closeNow, nextPage, progressPercent, instruction, content);
        }
    }

    private unsafe void ApplyNavigation(nint hwnd, TaskDialogPage nextPage)
    {
        CancelCurrentWork();
        var nextBlock = new TaskDialogNativeBlock(
            nextPage,
            _largeIcon,
            &CallbackEntry,
            GCHandle.ToIntPtr(_selfHandle));
        TaskDialogNativeBlock? previousBlock;
        lock (_sync)
        {
            _currentPage = nextPage;
            previousBlock = _activeBlock;
            _activeBlock = nextBlock;
        }

        _ = NativeMethods.SendMessage(
            hwnd,
            NativeMethods.TdmNavigatePage,
            0,
            (nint)Unsafe.AsPointer(ref nextBlock.Config));
        previousBlock?.Dispose();
    }

    private static void SendElementText(nint hwnd, nuint element, string text)
    {
        nint pointer = Marshal.StringToHGlobalUni(text);
        try
        {
            _ = NativeMethods.SendMessage(hwnd, NativeMethods.TdmUpdateElementText, element, pointer);
        }
        finally
        {
            Marshal.FreeHGlobal(pointer);
        }
    }

    private static void OnHyperlinkClicked(nint lParam)
    {
        string? url = Marshal.PtrToStringUni(lParam);
        if (!ReleaseSelector.IsTrustedReleasePageUrl(url, out Uri? safeUri) || safeUri is null)
        {
            return;
        }

        try
        {
            using var browser = Process.Start(new ProcessStartInfo(safeUri.AbsoluteUri)
            {
                UseShellExecute = true,
            });
        }
        catch (Exception ex) when (ex is Win32Exception or InvalidOperationException)
        {
            Trace.WriteLine($"Could not open release page link: {ex.Message}");
        }
    }

    private void CancelCurrentWork()
    {
        CancellationTokenSource? cts;
        lock (_sync)
        {
            cts = _pageCts;
            _pageCts = null;
        }

        if (cts is not null)
        {
            try
            {
                cts.Cancel();
            }
            catch (ObjectDisposedException ex)
            {
                Trace.WriteLine($"Updater token already disposed: {ex.Message}");
            }

            cts.Dispose();
        }
    }

    private void LoadApplicationIcon()
    {
        string? processPath = Environment.ProcessPath;
        if (string.IsNullOrWhiteSpace(processPath) || !File.Exists(processPath))
        {
            return;
        }

        uint extracted = NativeMethods.ExtractIconEx(processPath, 0, out nint large, out nint small, 1);
        if (extracted > 0)
        {
            _largeIcon = large;
            _smallIcon = small;
        }
    }

    private void DestroyApplicationIcon()
    {
        if (_largeIcon != 0)
        {
            _ = NativeMethods.DestroyIcon(_largeIcon);
            _largeIcon = 0;
        }

        if (_smallIcon != 0)
        {
            _ = NativeMethods.DestroyIcon(_smallIcon);
            _smallIcon = 0;
        }
    }
}
