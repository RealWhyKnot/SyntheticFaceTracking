using System.Globalization;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.Recorder;

internal static class Program
{
    private const string StopFileName = "STOP.txt";
    private const string SolutionFileName = "SyntheticFaceTracking.slnx";
    private const string InstanceMutexName = @"Local\SyntheticFaceTracking.Recorder";
    private const int JawDropIndex = 24;
    private static readonly TimeSpan SignalGrace = TimeSpan.FromSeconds(4);
    private static readonly TimeSpan StopFileInterval = TimeSpan.FromSeconds(1);
    private static readonly TimeSpan DiskErrorBackoff = TimeSpan.FromSeconds(5);

    public static int Main(string[] args)
    {
        AppDomain.CurrentDomain.UnhandledException += (_, eventArgs) => Console.Error.WriteLine($"crash: {eventArgs.ExceptionObject}");
        TaskScheduler.UnobservedTaskException += (_, eventArgs) => Console.Error.WriteLine($"unobserved task error: {eventArgs.Exception}");

        if (!CommandLine.TryParse(args, out CommandLine command, out string error))
        {
            Console.Error.WriteLine(error);
            Console.Error.WriteLine(CommandLine.Usage);
            return 2;
        }

        if (command.LogFile is null)
        {
            return Run(command);
        }

        using StreamWriter logFile = LogFile.Open(command.LogFile);
        using var shared = TextWriter.Synchronized(logFile);
        Console.SetOut(shared);
        Console.SetError(shared);
        return Run(command);
    }

    private static int Run(CommandLine command) =>
        command.Command switch
        {
            "list-devices" => ListDevices(),
            "probe" => Probe(command.MapName),
            "help" => PrintUsage(),
            _ => Record(command),
        };

    private static int PrintUsage()
    {
        Console.WriteLine(CommandLine.Usage);
        return 0;
    }

    private static int ListDevices()
    {
        IReadOnlyList<CaptureDeviceInfo> devices = CaptureDevices.List();
        if (devices.Count == 0)
        {
            Console.WriteLine("No active microphones found.");
            return 1;
        }

        foreach (CaptureDeviceInfo device in devices)
        {
            string marks = (device.IsCommunicationsDefault, device.IsConsoleDefault) switch
            {
                (true, true) => "  [default, used when --device is not set]",
                (true, false) => "  [default communications, used when --device is not set]",
                (false, true) => "  [default]",
                _ => string.Empty,
            };
            Console.WriteLine($"{device.Name}{marks}");
        }

        return 0;
    }

    private static int Probe(string mapName)
    {
        using var source = new SharedMemoryFaceSource(mapName);
        byte[] first = new byte[VdFaceState.Size];
        byte[] second = new byte[VdFaceState.Size];
        if (!source.TryRead(first))
        {
            Console.WriteLine($"{mapName}: not found. Start the Virtual Desktop Streamer and turn on \"Forward tracking data to PC\".");
            return 1;
        }

        Thread.Sleep(500);
        _ = source.TryRead(second);
        var state = VdFaceState.FromBytes(second);
        bool changing = !first.AsSpan().SequenceEqual(second);
        Console.WriteLine($"{mapName}: found ({VdFaceState.Size} bytes)");
        Console.WriteLine($"tracking active: {YesNo(state.IsTrackingActive())}, face: {YesNo(state.IsFaceValid)}, eyes: {YesNo(state.IsEyeValid)}");
        Console.WriteLine(string.Create(
            CultureInfo.InvariantCulture,
            $"face flags: 0x{state.FaceFlags:X2}, jaw drop: {state.Expression(JawDropIndex):0.000}, data changing: {YesNo(changing)}"));
        return 0;
    }

    private static string YesNo(bool value) => value ? "yes" : "no";

    private static int Record(CommandLine command)
    {
        string dataDirectory = Path.GetFullPath(command.DataDirectory ?? DefaultDataDirectory());
        Directory.CreateDirectory(dataDirectory);
        var log = new RecorderLog(Console.Out, TimeProvider.System);
        CheckDevice(command.Device, log);

        using var instance = new Mutex(initiallyOwned: true, InstanceMutexName, out bool firstInstance);
        if (!firstInstance)
        {
            log.Error($"the recorder is already running. Stop it with Ctrl+C in its window or by creating {StopFileName} in {dataDirectory}");
            return 3;
        }

        var options = new RecorderOptions
        {
            DataDirectory = dataDirectory,
            DeviceFilter = command.Device,
            IdleTimeout = TimeSpan.FromSeconds(command.IdleTimeoutSeconds),
            PollHz = command.PollHz,
        };
        string stopFile = Path.Combine(dataDirectory, StopFileName);
        DeleteStopFile(stopFile);

        using var cancel = new CancellationTokenSource();
        using var finished = new ManualResetEventSlim();
        void OnSignal(PosixSignalContext context)
        {
            context.Cancel = true;
            cancel.Cancel();
            if (context.Signal != PosixSignal.SIGINT)
            {
                _ = finished.Wait(SignalGrace, CancellationToken.None);
            }
        }

        using var sigint = PosixSignalRegistration.Create(PosixSignal.SIGINT, OnSignal);
        using var sigterm = PosixSignalRegistration.Create(PosixSignal.SIGTERM, OnSignal);
        using var sighup = PosixSignalRegistration.Create(PosixSignal.SIGHUP, OnSignal);

        log.Info($"saving sessions to {dataDirectory}");
        log.Info($"waiting for Virtual Desktop face tracking. Stop with Ctrl+C or create {stopFile}");
        RunLoop(options, command.MapName, log, stopFile, cancel.Token);
        log.Info("stopped");
        finished.Set();
        return 0;
    }

    private static void RunLoop(
        RecorderOptions options,
        string mapName,
        RecorderLog log,
        string stopFile,
        CancellationToken cancellationToken)
    {
        TimeProvider time = TimeProvider.System;
        using var face = new SharedMemoryFaceSource(mapName);
        using var audio = new AudioCaptureService(options.DeviceFilter, time, log);
        using var coordinator = new RecorderCoordinator(face, audio, options, time, log);
        using var ticker = new HighResolutionTicker(time);
        long stopCheckTicks = (long)(StopFileInterval.TotalSeconds * time.TimestampFrequency);
        long nextStopCheck = 0;
        long deadline = time.GetTimestamp();
        while (!cancellationToken.IsCancellationRequested)
        {
            TimeSpan delay;
            try
            {
                delay = coordinator.Step();
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                log.Error($"disk error, closing the session and retrying in 5 s: {ex.Message}");
                coordinator.Abort("disk error");
                delay = DiskErrorBackoff;
            }

            long now = time.GetTimestamp();
            if (now >= nextStopCheck)
            {
                nextStopCheck = now + stopCheckTicks;
                if (File.Exists(stopFile))
                {
                    DeleteStopFile(stopFile);
                    log.Info($"found {StopFileName}, stopping");
                    break;
                }
            }

            deadline = Math.Max(deadline + (long)(delay.TotalSeconds * time.TimestampFrequency), now);
            if (!ticker.WaitUntil(deadline, cancellationToken))
            {
                break;
            }
        }

        coordinator.Shutdown();
    }

    private static void CheckDevice(string? filter, RecorderLog log)
    {
        using NAudio.CoreAudioApi.MMDevice? device = CaptureDevices.Resolve(filter);
        if (device is null)
        {
            log.Warn(filter is null
                ? "no default microphone yet. Sessions record face only until one shows up. Run list-devices and pass one with --device"
                : $"no microphone matches \"{filter}\" yet. Sessions record face only until it shows up. Run list-devices to see the names");
            return;
        }

        log.Info($"mic: {device.FriendlyName}");
    }

    private static void DeleteStopFile(string stopFile)
    {
        if (!File.Exists(stopFile))
        {
            return;
        }

        try
        {
            File.Delete(stopFile);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Console.Error.WriteLine($"could not remove {stopFile}: {ex.Message}");
        }
    }

    private static string DefaultDataDirectory()
    {
        for (DirectoryInfo? dir = new(AppContext.BaseDirectory); dir is not null; dir = dir.Parent)
        {
            if (File.Exists(Path.Combine(dir.FullName, SolutionFileName)))
            {
                return Path.Combine(dir.FullName, "data", "sessions");
            }
        }

        return Path.Combine(AppContext.BaseDirectory, "data", "sessions");
    }
}
