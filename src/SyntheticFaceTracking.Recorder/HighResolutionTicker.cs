using System.ComponentModel;
using System.Runtime.InteropServices;
using Microsoft.Win32.SafeHandles;

namespace SyntheticFaceTracking.Recorder;

internal sealed class HighResolutionTicker : IDisposable
{
    private const long HundredNanosecondsPerSecond = 10_000_000;

    private readonly TimerHandle _timer;
    private readonly TimeProvider _time;

    public HighResolutionTicker(TimeProvider time)
    {
        _time = time;
        SafeWaitHandle handle = NativeMethods.CreateWaitableTimerEx(
            0, 0, NativeMethods.CreateWaitableTimerHighResolution, NativeMethods.TimerAllAccess);
        if (handle.IsInvalid)
        {
            handle.Dispose();
            handle = NativeMethods.CreateWaitableTimerEx(0, 0, 0, NativeMethods.TimerAllAccess);
        }

        if (handle.IsInvalid)
        {
            int error = Marshal.GetLastPInvokeError();
            handle.Dispose();
            throw new Win32Exception(error, "CreateWaitableTimerEx failed");
        }

        _timer = new TimerHandle(handle);
    }

    public bool WaitUntil(long deadlineTimestamp, CancellationToken cancellationToken)
    {
        long remaining = deadlineTimestamp - _time.GetTimestamp();
        if (remaining <= 0)
        {
            return !cancellationToken.IsCancellationRequested;
        }

        double scaled = remaining * (double)HundredNanosecondsPerSecond / _time.TimestampFrequency;
        long ticks = scaled >= long.MaxValue ? long.MaxValue : Math.Max(1L, (long)scaled);
        long due = -ticks;
        return NativeMethods.SetWaitableTimer(_timer.SafeWaitHandle, in due, 0, 0, 0, resume: false)
            ? WaitHandle.WaitAny([_timer, cancellationToken.WaitHandle]) == 0
            : throw new Win32Exception(Marshal.GetLastPInvokeError(), "SetWaitableTimer failed");
    }

    public void Dispose() => _timer.Dispose();

    private sealed class TimerHandle : WaitHandle
    {
        public TimerHandle(SafeWaitHandle handle)
        {
            SafeWaitHandle = handle;
        }
    }
}
