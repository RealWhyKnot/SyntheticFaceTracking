using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class VrChatWindowLocator
{
    private const int MinWindowWidth = 160;
    private const int MinWindowHeight = 120;
    private const int TitleBufferLength = 256;
    private const int ClassBufferLength = 64;
    private static readonly TimeSpan FallbackRescanInterval = TimeSpan.FromSeconds(2);

    private readonly TimeProvider _time;
    private readonly string? _customTitleFilter;
    private nint _cachedHandle;
    private bool _cachedIsFallback;
    private long _lastFullScanAt;

    public VrChatWindowLocator(TimeProvider time, string? customTitleFilter = null)
    {
        _time = time;
        _customTitleFilter = string.IsNullOrWhiteSpace(customTitleFilter) ? null : customTitleFilter.Trim();
    }

    public bool TryLocate(out TargetWindowInfo target)
    {
        long now = _time.GetTimestamp();
        if (!TryValidateCachedWindow(now, out nint hwnd, out ScreenRect clientRect)
            && !TryScanWindows(now, out hwnd, out clientRect))
        {
            target = default;
            return false;
        }

        bool isForeground = Win32CaptureNative.GetForegroundWindow() == hwnd;
        target = new TargetWindowInfo(hwnd, clientRect, isForeground);
        return true;
    }

    private bool TryValidateCachedWindow(long now, out nint hwnd, out ScreenRect clientRect)
    {
        hwnd = _cachedHandle;
        clientRect = default;
        if (hwnd == 0)
        {
            return false;
        }

        if (_cachedIsFallback && _time.GetElapsedTime(_lastFullScanAt, now) >= FallbackRescanInterval)
        {
            return false;
        }

        if (!Win32CaptureNative.IsWindowVisible(hwnd)
            || Win32CaptureNative.IsIconic(hwnd)
            || IsCloaked(hwnd)
            || !MatchesExpectedWindow(hwnd, _customTitleFilter, _cachedIsFallback)
            || !TryGetClientScreenRect(hwnd, out clientRect))
        {
            _cachedHandle = 0;
            _cachedIsFallback = false;
            return false;
        }

        return true;
    }

    private bool TryScanWindows(long now, out nint hwnd, out ScreenRect clientRect)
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

        bool isFallback = state.Primary == 0 && state.Fallback != 0;
        hwnd = state.Primary != 0 ? state.Primary : state.Fallback;
        if (hwnd == 0 || !TryGetClientScreenRect(hwnd, out clientRect))
        {
            _cachedHandle = 0;
            _cachedIsFallback = false;
            clientRect = default;
            return false;
        }

        _cachedHandle = hwnd;
        _cachedIsFallback = isFallback;
        return true;
    }

    private static bool MatchesExpectedWindow(nint hwnd, string? customFilter, bool isFallback)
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
            return title.Contains(customFilter.AsSpan(), StringComparison.OrdinalIgnoreCase);
        }

        if (isFallback)
        {
            return title.StartsWith("VR View".AsSpan(), StringComparison.Ordinal);
        }

        if (!title.Equals("VRChat".AsSpan(), StringComparison.Ordinal))
        {
            return false;
        }

        char* classBuf = stackalloc char[ClassBufferLength];
        int classLen = Win32CaptureNative.GetClassName(hwnd, classBuf, ClassBufferLength);
        return classLen > 0
            && new ReadOnlySpan<char>(classBuf, Math.Min(classLen, ClassBufferLength)).Equals("UnityWndClass".AsSpan(), StringComparison.Ordinal);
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
                return 0;
            }

            return 1;
        }

        if (title.Equals("VRChat".AsSpan(), StringComparison.Ordinal))
        {
            char* classBuf = stackalloc char[ClassBufferLength];
            int classLen = Win32CaptureNative.GetClassName(hwnd, classBuf, ClassBufferLength);
            if (classLen > 0
                && new ReadOnlySpan<char>(classBuf, Math.Min(classLen, ClassBufferLength)).Equals("UnityWndClass".AsSpan(), StringComparison.Ordinal)
                && !IsCloaked(hwnd)
                && TryGetClientScreenRect(hwnd, out _))
            {
                state.Primary = hwnd;
                return 0;
            }
        }
        else if (state.Fallback == 0
            && title.StartsWith("VR View".AsSpan(), StringComparison.Ordinal)
            && !IsCloaked(hwnd)
            && TryGetClientScreenRect(hwnd, out _))
        {
            state.Fallback = hwnd;
        }

        return 1;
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

        public nint Fallback { get; set; }
    }
}
