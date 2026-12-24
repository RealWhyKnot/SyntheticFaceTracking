using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class VrChatWindowLocator
{
    private const int MinWindowWidth = 160;
    private const int MinWindowHeight = 120;
    private const int TitleBufferLength = 256;
    private const int ClassBufferLength = 64;
    private const int OcclusionSamples = 8;
    private static readonly TimeSpan FallbackRescanInterval = TimeSpan.FromSeconds(2);
    private static readonly TimeSpan OcclusionCheckInterval = TimeSpan.FromMilliseconds(250);

    private readonly TimeProvider _time;
    private readonly string? _customTitleFilter;
    private nint _cachedHandle;
    private bool _cachedIsFallback;
    private long _lastFullScanAt;
    private long _lastOcclusionAt;
    private float _cachedVisibleFraction = 1.0f;

    public VrChatWindowLocator(TimeProvider time, string? customTitleFilter = null)
    {
        _time = time;
        _customTitleFilter = string.IsNullOrWhiteSpace(customTitleFilter) ? null : customTitleFilter.Trim();
    }

    public bool TryLocate(out TargetWindowInfo target)
    {
        long now = _time.GetTimestamp();
        if (!TryValidateCachedWindow(now, out nint hwnd, out ScreenRect clientRect))
        {
            if (!TryScanWindows(now, out hwnd, out clientRect))
            {
                target = default;
                return false;
            }
        }

        bool isForeground = Win32CaptureNative.GetForegroundWindow() == hwnd;
        float visibleFraction = ComputeVisibleFraction(hwnd, clientRect, isForeground, now);
        (bool cursorVisible, float cursorNormX, float cursorNormY) = ReadCursor(clientRect, isForeground);

        target = new TargetWindowInfo(hwnd, clientRect, isForeground, visibleFraction, cursorVisible, cursorNormX, cursorNormY);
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
            Win32CaptureNative.EnumWindows(&OnWindow, GCHandle.ToIntPtr(handle));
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
        _lastOcclusionAt = 0;
        return true;
    }

    private float ComputeVisibleFraction(nint hwnd, ScreenRect clientRect, bool isForeground, long now)
    {
        if (isForeground)
        {
            _cachedVisibleFraction = 1.0f;
            _lastOcclusionAt = now;
            return 1.0f;
        }

        if (_lastOcclusionAt == 0 || _time.GetElapsedTime(_lastOcclusionAt, now) >= OcclusionCheckInterval)
        {
            _cachedVisibleFraction = EstimateVisibleFraction(hwnd, clientRect);
            _lastOcclusionAt = now;
        }

        return _cachedVisibleFraction;
    }

    private static (bool Visible, float NormX, float NormY) ReadCursor(ScreenRect clientRect, bool isForeground)
    {
        if (!isForeground)
        {
            return (false, 0.0f, 0.0f);
        }

        var cursor = new Win32CaptureNative.CursorInfo { Size = Marshal.SizeOf<Win32CaptureNative.CursorInfo>() };
        if (!Win32CaptureNative.GetCursorInfo(ref cursor)
            || (cursor.Flags & Win32CaptureNative.CursorShowing) == 0
            || !clientRect.Contains(cursor.ScreenPos.ScreenX, cursor.ScreenPos.ScreenY))
        {
            return (false, 0.0f, 0.0f);
        }

        float pointerX = (float)(cursor.ScreenPos.ScreenX - clientRect.Left) / clientRect.Width;
        float pointerY = (float)(cursor.ScreenPos.ScreenY - clientRect.Top) / clientRect.Height;
        return (true, Math.Clamp((pointerX * 2.0f) - 1.0f, -1.0f, 1.0f), Math.Clamp(1.0f - (pointerY * 2.0f), -1.0f, 1.0f));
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

    private static float EstimateVisibleFraction(nint targetHwnd, ScreenRect targetRect)
    {
        ulong coveredMask = 0;
        int targetWidth = targetRect.Width;
        int targetHeight = targetRect.Height;
        int inspected = 0;
        nint current = Win32CaptureNative.GetWindow(targetHwnd, Win32CaptureNative.GwHwndPrev);

        while (current != 0 && inspected < 64 && coveredMask != ulong.MaxValue)
        {
            inspected++;
            if (IsOpaqueCoveringWindow(current, out ScreenRect bounds))
            {
                ScreenRect overlap = targetRect.Intersect(bounds);
                if (!overlap.IsEmpty)
                {
                    for (int gy = 0; gy < OcclusionSamples; gy++)
                    {
                        int py = targetRect.Top + (((gy * 2) + 1) * targetHeight / (OcclusionSamples * 2));
                        if (py < overlap.Top || py >= overlap.Bottom)
                        {
                            continue;
                        }

                        for (int gx = 0; gx < OcclusionSamples; gx++)
                        {
                            int px = targetRect.Left + (((gx * 2) + 1) * targetWidth / (OcclusionSamples * 2));
                            if (px >= overlap.Left && px < overlap.Right)
                            {
                                coveredMask |= 1UL << ((gy * OcclusionSamples) + gx);
                            }
                        }
                    }
                }
            }

            current = Win32CaptureNative.GetWindow(current, Win32CaptureNative.GwHwndPrev);
        }

        int covered = System.Numerics.BitOperations.PopCount(coveredMask);
        return 1.0f - ((float)covered / (OcclusionSamples * OcclusionSamples));
    }

    private static bool IsOpaqueCoveringWindow(nint hwnd, out ScreenRect bounds)
    {
        bounds = default;
        if (!Win32CaptureNative.IsWindowVisible(hwnd) || Win32CaptureNative.IsIconic(hwnd) || IsCloaked(hwnd))
        {
            return false;
        }

        int exStyle = Win32CaptureNative.GetWindowLong(hwnd, Win32CaptureNative.GwlExStyle);
        return (exStyle & Win32CaptureNative.WsExTransparent) == 0
            && ((exStyle & Win32CaptureNative.WsExLayered) == 0
                || !Win32CaptureNative.GetLayeredWindowAttributes(hwnd, out _, out byte alpha, out uint flags)
                || (flags & Win32CaptureNative.LwaAlpha) == 0
                || alpha >= 200)
            && (Win32CaptureNative.DwmGetWindowAttribute(hwnd, Win32CaptureNative.DwmaExtendedFrameBounds, out bounds, Marshal.SizeOf<ScreenRect>()) == 0
                || Win32CaptureNative.GetWindowRect(hwnd, out bounds))
            && bounds.Width >= 80
            && bounds.Height >= 60;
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
