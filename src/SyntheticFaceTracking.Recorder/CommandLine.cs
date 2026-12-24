using System.Globalization;

namespace SyntheticFaceTracking.Recorder;

internal sealed record CommandLine(string Command, string? DataDirectory, string? Device, int IdleTimeoutSeconds, int PollHz)
{
    public const string Usage = """
        Usage:
          SyntheticFaceTracking.Recorder record [--data-dir <path>] [--device <name part>] [--idle-timeout-s 30] [--poll-hz 120] [--map-name <name>] [--log-file <path>]
          SyntheticFaceTracking.Recorder list-devices
          SyntheticFaceTracking.Recorder probe [--map-name <name>]

        record        Waits for Virtual Desktop face tracking, then saves mic audio and face data per session.
                      Stop with Ctrl+C or by creating STOP.txt in the data folder.
        list-devices  Shows the microphones you can pass to --device.
        probe         Checks once whether Virtual Desktop is sharing face tracking right now.
        --map-name    Reads face data from another shared memory name (for testing without VR).
        --log-file    Writes the log to this file instead of the console.
        """;

    public string MapName { get; init; } = SharedMemoryFaceSource.MapName;

    public string? LogFile { get; init; }

    public static bool TryParse(string[] args, out CommandLine result, out string error)
    {
        result = new CommandLine("record", DataDirectory: null, Device: null, IdleTimeoutSeconds: 30, PollHz: 120);
        error = string.Empty;
        int index = 0;
        if (args.Length > 0 && !args[0].StartsWith('-'))
        {
            result = result with { Command = args[0] };
            index = 1;
        }

        for (; index < args.Length; index++)
        {
            string name = args[index];
            if (name is "--list-devices" or "--probe" or "--help" or "-h")
            {
                result = result with { Command = name.TrimStart('-') is "h" ? "help" : name.TrimStart('-') };
                continue;
            }

            if (index + 1 >= args.Length)
            {
                error = $"{name} needs a value";
                return false;
            }

            string value = args[++index];
            switch (name)
            {
                case "--data-dir":
                    result = result with { DataDirectory = value };
                    break;
                case "--map-name":
                    result = result with { MapName = value };
                    break;
                case "--log-file":
                    result = result with { LogFile = value };
                    break;
                case "--device":
                    result = result with { Device = value };
                    break;
                case "--idle-timeout-s" when TryPositive(value, out int seconds):
                    result = result with { IdleTimeoutSeconds = seconds };
                    break;
                case "--poll-hz" when TryPositive(value, out int hz) && hz <= 500:
                    result = result with { PollHz = hz };
                    break;
                default:
                    error = $"unknown option or bad value: {name} {value}";
                    return false;
            }
        }

        if (result.Command is not ("record" or "list-devices" or "probe" or "help"))
        {
            error = $"unknown command: {result.Command}";
            return false;
        }

        return true;
    }

    private static bool TryPositive(string text, out int value) =>
        int.TryParse(text, NumberStyles.Integer, CultureInfo.InvariantCulture, out value) && value > 0;
}
