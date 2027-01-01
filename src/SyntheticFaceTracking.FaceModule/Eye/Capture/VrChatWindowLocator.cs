using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class VrChatWindowLocator
{
    private const int MinWindowWidth = 160;
    private const int MinWindowHeight = 120;
    private const int TitleBufferLength = 256;
    private const int ClassBufferLength = 64;
    private const int ProcessPathBufferLength = 512;
    private static readonly TimeSpan FallbackRescanInterval = TimeSpan.FromSeconds(2);

    private readonly TimeProvider _time;
    private readonly string? _customTitleFilter;
    private nint _cachedHandle;
    private CaptureWindowKind _cachedKind;
    private long _lastFullScanAt;

    public VrChatWindowLocator(TimeProvider time, string? customTitleFilter = null)
    {
        _time = time;
        _customTitleFilter = string.IsNullOrWhiteSpace(customTitleFilter) ? null : customTitleFilter.Trim();
    }

    public bool TryLocate(out TargetWindowInfo target)
    {
        long now = _time.GetTimestamp();
        if (!TryValidateCachedWindow(now, out nint hwnd, out CaptureWindowKind kind, out ScreenRect clientRect)
            && !TryScanWindows(now, out hwnd, out kind, out clientRect))
        {
            target = default;
            return false;
        }

        bool isForeground = Win32CaptureNative.GetForegroundWindow() == hwnd;
        target = new TargetWindowInfo(hwnd, clientRect, isForeground, kind);
        return true;
    }

    internal static (nint Handle, CaptureWindowKind Kind) SelectPreferred(
        ReadOnlySpan<WindowCandidate> candidates,
        string? customFilter)
    {
        string? normalizedFilter = string.IsNullOrWhiteSpace(customFilter) ? null : customFilter.Trim();
        nint fallbackHandle = 0;

        for (int index = 0; index < candidates.Length; index++)
        {
            WindowCandidate candidate = candidates[index];
            if (candidate.Handle == 0 || string.IsNullOrEmpty(candidate.Title))
            {
                continue;
            }

            bool hasProcessName = !string.IsNullOrWhiteSpace(candidate.ProcessName);
            ReadOnlySpan<char> processName = hasProcessName
                ? ExtractProcessStem(candidate.ProcessName.AsSpan())
                : [];
            CaptureWindowKind kind = ClassifyCandidate(
                candidate.Title.AsSpan(),
                candidate.ClassName.AsSpan(),
                processName,
                hasProcessName,
                normalizedFilter);

            if (kind is CaptureWindowKind.Custom or CaptureWindowKind.SteamVrView)
            {
                return (candidate.Handle, kind);
            }

            if (kind == CaptureWindowKind.VrChat && fallbackHandle == 0)
            {
                fallbackHandle = candidate.Handle;
            }
        }

        return fallbackHandle != 0
            ? (fallbackHandle, CaptureWindowKind.VrChat)
            : (0, CaptureWindowKind.None);
    }

    internal static CaptureWindowKind ClassifyCandidate(
        ReadOnlySpan<char> title,
        ReadOnlySpan<char> className,
        ReadOnlySpan<char> processName,
        bool hasProcessName,
        string? customFilter) =>
        customFilter is not null
            ? title.Contains(customFilter.AsSpan(), StringComparison.OrdinalIgnoreCase)
                ? CaptureWindowKind.Custom
                : CaptureWindowKind.None
            : IsSteamVrViewWindow(title, className, processName, hasProcessName)
                ? CaptureWindowKind.SteamVrView
                : IsVrChatWindow(title, className)
                    ? CaptureWindowKind.VrChat
                    : CaptureWindowKind.None;

    internal static ReadOnlySpan<char> ExtractProcessStem(ReadOnlySpan<char> imagePath)
    {
        ReadOnlySpan<char> trimmed = imagePath.Trim();
        int slash = trimmed.LastIndexOfAny('\\', '/');
        ReadOnlySpan<char> fileName = slash >= 0 ? trimmed[(slash + 1)..] : trimmed;
        return fileName.EndsWith(".exe".AsSpan(), StringComparison.OrdinalIgnoreCase)
            ? fileName[..^4]
            : fileName;
    }

    private bool TryValidateCachedWindow(
        long now,
        out nint hwnd,
        out CaptureWindowKind kind,
        out ScreenRect clientRect)
    {
        hwnd = _cachedHandle;
        kind = _cachedKind;
        clientRect = default;
        if (hwnd == 0 || kind == CaptureWindowKind.None)
        {
            return false;
        }

        bool isFallback = kind == CaptureWindowKind.VrChat && _customTitleFilter is null;
        if (isFallback && _time.GetElapsedTime(_lastFullScanAt, now) >= FallbackRescanInterval)
        {
            return false;
        }

        if (!Win32CaptureNative.IsWindowVisible(hwnd)
            || Win32CaptureNative.IsIconic(hwnd)
            || IsCloaked(hwnd)
            || !MatchesExpectedWindow(hwnd, _customTitleFilter, kind)
            || !TryGetClientScreenRect(hwnd, out clientRect))
        {
            _cachedHandle = 0;
            _cachedKind = CaptureWindowKind.None;
            kind = CaptureWindowKind.None;
            return false;
        }

        return true;
    }

    private bool TryScanWindows(
        long now,
        out nint hwnd,
        out CaptureWindowKind kind,
        out ScreenRect clientRect)
    {
        _lastFullScanAt = now;
        var state = new SearchState(_customTitleFilter);
        var handle = GCHandle.Alloc(state);
        try
        {
            _ = Win32CaptureNative.EnumWindows(&OnWindow, GCHandle.ToIntPtr(handle));
        }
        finally
        {
            handle.Free();
        }

        if (state.Primary != 0)
        {
            hwnd = state.Primary;
            kind = state.PrimaryKind;
        }
        else if (state.Fallback != 0)
        {
            hwnd = state.Fallback;
            kind = state.FallbackKind;
        }
        else
        {
            hwnd = 0;
            kind = CaptureWindowKind.None;
        }

        if (hwnd == 0 || !TryGetClientScreenRect(hwnd, out clientRect))
        {
            _cachedHandle = 0;
            _cachedKind = CaptureWindowKind.None;
            kind = CaptureWindowKind.None;
            clientRect = default;
            return false;
        }

        _cachedHandle = hwnd;
        _cachedKind = kind;
        return true;
    }

    private static bool MatchesExpectedWindow(nint hwnd, string? customFilter, CaptureWindowKind expectedKind)
    {
        char* titleBuf = stackalloc char[TitleBufferLength];
        int titleLen = Win32CaptureNative.GetWindowText(hwnd, titleBuf, TitleBufferLength);
        if (titleLen <= 0)
        {
            return false;
        }

        ReadOnlySpan<char> title = new(titleBuf, Math.Min(titleLen, TitleBufferLength));
        if (customFilter is not null)
        {
            return expectedKind == CaptureWindowKind.Custom
                && title.Contains(customFilter.AsSpan(), StringComparison.OrdinalIgnoreCase);
        }

        if (expectedKind == CaptureWindowKind.SteamVrView)
        {
            if (!title.StartsWith("VR View".AsSpan(), StringComparison.Ordinal))
            {
                return false;
            }

            char* procBuf = stackalloc char[ProcessPathBufferLength];
            bool hasProcess = TryGetProcessStem(hwnd, procBuf, ProcessPathBufferLength, out ReadOnlySpan<char> processStem);
            char* classBuf = stackalloc char[ClassBufferLength];
            ReadOnlySpan<char> className = hasProcess ? [] : ReadClassName(hwnd, classBuf, ClassBufferLength);
            return ClassifyCandidate(title, className, processStem, hasProcess, customFilter: null) == CaptureWindowKind.SteamVrView;
        }

        if (expectedKind == CaptureWindowKind.VrChat)
        {
            if (!title.Equals("VRChat".AsSpan(), StringComparison.Ordinal))
            {
                return false;
            }

            char* classBuf = stackalloc char[ClassBufferLength];
            ReadOnlySpan<char> className = ReadClassName(hwnd, classBuf, ClassBufferLength);
            return ClassifyCandidate(title, className, [], hasProcessName: false, customFilter: null) == CaptureWindowKind.VrChat;
        }

        return false;
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvStdcall)])]
    private static int OnWindow(nint hwnd, nint param)
    {
        if (param == 0 || !Win32CaptureNative.IsWindowVisible(hwnd) || Win32CaptureNative.IsIconic(hwnd))
        {
            return 1;
        }

        if (GCHandle.FromIntPtr(param).Target is not SearchState state)
        {
            return 0;
        }

        char* titleBuf = stackalloc char[TitleBufferLength];
        int titleLen = Win32CaptureNative.GetWindowText(hwnd, titleBuf, TitleBufferLength);
        if (titleLen <= 0)
        {
            return 1;
        }

        ReadOnlySpan<char> title = new(titleBuf, Math.Min(titleLen, TitleBufferLength));
        return ClassifyWindow(hwnd, title, state);
    }

    private static int ClassifyWindow(nint hwnd, ReadOnlySpan<char> title, SearchState state)
    {
        if (state.CustomFilter is not null)
        {
            if (title.Contains(state.CustomFilter.AsSpan(), StringComparison.OrdinalIgnoreCase)
                && !IsCloaked(hwnd)
                && TryGetClientScreenRect(hwnd, out _))
            {
                state.Primary = hwnd;
                state.PrimaryKind = CaptureWindowKind.Custom;
                return 0;
            }

            return 1;
        }

        if (title.StartsWith("VR View".AsSpan(), StringComparison.Ordinal))
        {
            char* procBuf = stackalloc char[ProcessPathBufferLength];
            bool hasProcess = TryGetProcessStem(hwnd, procBuf, ProcessPathBufferLength, out ReadOnlySpan<char> processStem);
            char* classBuf = stackalloc char[ClassBufferLength];
            ReadOnlySpan<char> className = hasProcess ? [] : ReadClassName(hwnd, classBuf, ClassBufferLength);
            if (ClassifyCandidate(title, className, processStem, hasProcess, customFilter: null) == CaptureWindowKind.SteamVrView
                && !IsCloaked(hwnd)
                && TryGetClientScreenRect(hwnd, out _))
            {
                state.Primary = hwnd;
                state.PrimaryKind = CaptureWindowKind.SteamVrView;
                return 0;
            }

            return 1;
        }

        if (state.Fallback == 0 && title.Equals("VRChat".AsSpan(), StringComparison.Ordinal))
        {
            char* classBuf = stackalloc char[ClassBufferLength];
            ReadOnlySpan<char> className = ReadClassName(hwnd, classBuf, ClassBufferLength);
            if (ClassifyCandidate(title, className, [], hasProcessName: false, customFilter: null) == CaptureWindowKind.VrChat
                && !IsCloaked(hwnd)
                && TryGetClientScreenRect(hwnd, out _))
            {
                state.Fallback = hwnd;
                state.FallbackKind = CaptureWindowKind.VrChat;
            }
        }

        return 1;
    }

    private static bool IsSteamVrViewWindow(
        ReadOnlySpan<char> title,
        ReadOnlySpan<char> className,
        ReadOnlySpan<char> processName,
        bool hasProcessName) =>
        title.StartsWith("VR View".AsSpan(), StringComparison.Ordinal)
        && (hasProcessName
            ? processName.Equals("vrmonitor".AsSpan(), StringComparison.OrdinalIgnoreCase)
                || processName.Equals("vrcompositor".AsSpan(), StringComparison.OrdinalIgnoreCase)
            : title.Equals("VR View".AsSpan(), StringComparison.Ordinal)
                && className.StartsWith("Qt".AsSpan(), StringComparison.Ordinal));

    private static bool IsVrChatWindow(ReadOnlySpan<char> title, ReadOnlySpan<char> className) =>
        title.Equals("VRChat".AsSpan(), StringComparison.Ordinal)
        && className.Equals("UnityWndClass".AsSpan(), StringComparison.Ordinal);

    private static ReadOnlySpan<char> ReadClassName(nint hwnd, char* buffer, int capacity)
    {
        int length = Win32CaptureNative.GetClassName(hwnd, buffer, capacity);
        return length > 0 ? new ReadOnlySpan<char>(buffer, Math.Min(length, capacity)) : [];
    }

    private static bool TryGetProcessStem(
        nint hwnd,
        char* buffer,
        int capacity,
        out ReadOnlySpan<char> stem)
    {
        stem = [];
        _ = Win32CaptureNative.GetWindowThreadProcessId(hwnd, out uint processId);
        if (processId == 0)
        {
            return false;
        }

        nint processHandle = Win32CaptureNative.OpenProcess(
            Win32CaptureNative.ProcessQueryLimitedInformation,
            inheritHandle: false,
            processId);
        if (processHandle == 0)
        {
            return false;
        }

        try
        {
            uint size = (uint)capacity;
            if (!Win32CaptureNative.QueryFullProcessImageName(processHandle, 0, buffer, ref size) || size == 0)
            {
                return false;
            }

            stem = ExtractProcessStem(new ReadOnlySpan<char>(buffer, (int)Math.Min(size, (uint)capacity)));
            return !stem.IsEmpty;
        }
        finally
        {
            _ = Win32CaptureNative.CloseHandle(processHandle);
        }
    }

    private static bool TryGetClientScreenRect(nint hwnd, out ScreenRect rect)
    {
        if (!Win32CaptureNative.GetClientRect(hwnd, out ScreenRect client)
            || client.Width < MinWindowWidth
            || client.Height < MinWindowHeight)
        {
            rect = default;
            return false;
        }

        var origin = new Win32CaptureNative.Point { ScreenX = client.Left, ScreenY = client.Top };
        if (!Win32CaptureNative.ClientToScreen(hwnd, ref origin))
        {
            rect = default;
            return false;
        }

        rect = new ScreenRect(origin.ScreenX, origin.ScreenY, origin.ScreenX + client.Width, origin.ScreenY + client.Height);
        return true;
    }

    private static bool IsCloaked(nint hwnd) =>
        Win32CaptureNative.DwmGetWindowAttribute(hwnd, Win32CaptureNative.DwmaCloaked, out int cloaked, sizeof(int)) == 0
        && cloaked != 0;

    private sealed class SearchState
    {
        public SearchState(string? customFilter)
        {
            CustomFilter = customFilter;
        }

        public string? CustomFilter { get; }

        public nint Primary { get; set; }

        public CaptureWindowKind PrimaryKind { get; set; }

        public nint Fallback { get; set; }

        public CaptureWindowKind FallbackKind { get; set; }
    }
}
