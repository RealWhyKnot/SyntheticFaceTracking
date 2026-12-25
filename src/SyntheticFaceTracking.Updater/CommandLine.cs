namespace SyntheticFaceTracking.Updater;

internal static class CommandLine
{
    public const string UsageText = """
        Synthetic Face Tracking Updater

        Usage:
          SyntheticFaceTracking.Updater.exe                   Open the updater window
          SyntheticFaceTracking.Updater.exe --check           Check whether a newer release is available
          SyntheticFaceTracking.Updater.exe --update          Download and install the latest verified release
          SyntheticFaceTracking.Updater.exe --version         Show installed updater and module versions

        Options:
          --channel <stable|beta>    Override the release channel
          --zip                      Update the module folder directly from the release ZIP
          --force                    Reinstall even if the same or a newer version is installed
          --yes, -y                  Apply updates without prompting in console mode
          --silent                   Non-interactive console update (exits 5 if VRCFaceTracking is running)
          --close-host               Politely close VRCFaceTracking before applying an update
          --relaunch-host            Restart VRCFaceTracking after updating
          --module-dir <path>        Override the VRCFaceTracking module directory
          --help, -h                 Show this message

        Exit codes:
          0   Up to date or updated
          1   Update check or install failed
          2   Invalid command-line arguments
          5   VRCFaceTracking is running during a silent update
          10  Update available (--check)
        """;

    public static bool TryParse(string[] args, out UpdaterOptions? options, out string? error)
    {
        options = null;
        error = null;
        var state = new ParseState();

        for (int index = 0; index < args.Length; index++)
        {
            string arg = args[index];
            if (arg is "--help" or "-h" or "/?")
            {
                state.Command = UpdaterCommand.Help;
                options = state.Build();
                return true;
            }

            if (!TryHandleArgument(args, ref index, state, out error))
            {
                return false;
            }
        }

        if (!state.HasExplicitCommand
            && (state.AssumeYes || state.CloseHost || state.RelaunchHost || state.ForceInstall || state.ForceZip))
        {
            state.Command = UpdaterCommand.Update;
        }

        options = state.Build();
        return true;
    }

    private static bool TryHandleArgument(string[] args, ref int index, ParseState state, out string? error)
    {
        error = null;
        string arg = args[index];
        switch (arg)
        {
            case "--check":
                return state.TrySetCommand(UpdaterCommand.Check, out error);
            case "--update":
                return state.TrySetCommand(UpdaterCommand.Update, out error);
            case "--version":
                return state.TrySetCommand(UpdaterCommand.Version, out error);
            case "--write-metadata":
                return state.TrySetCommand(UpdaterCommand.WriteMetadata, out error);
            case "--zip":
                state.ForceZip = true;
                return true;
            case "--force":
                state.ForceInstall = true;
                return true;
            case "--yes":
            case "-y":
                state.AssumeYes = true;
                return true;
            case "--silent":
                return ApplySilent(state);
            case "--close-host":
                state.CloseHost = true;
                return true;
            case "--relaunch-host":
                state.RelaunchHost = true;
                return true;
            case "--channel":
                return TryReadValue(args, ref index, "--channel", out string? channelValue, out error)
                    && TrySetChannel(channelValue, state, out error);
            case "--module-dir":
                return TryReadValue(args, ref index, "--module-dir", out state.ModuleDirectory, out error);
            case "--install-dir":
                return TryReadValue(args, ref index, "--install-dir", out state.InstallDirectory, out error);
            case "--version-tag":
                return TryReadValue(args, ref index, "--version-tag", out state.MetadataVersionTag, out error);
            default:
                if (arg.StartsWith("--channel=", StringComparison.Ordinal))
                {
                    return TrySetChannel(arg["--channel=".Length..], state, out error);
                }

                error = $"Unknown option '{arg}'. Run with --help for usage.";
                return false;
        }
    }

    private static bool ApplySilent(ParseState state)
    {
        state.Silent = true;
        state.AssumeYes = true;
        if (!state.HasExplicitCommand)
        {
            state.Command = UpdaterCommand.Update;
            state.HasExplicitCommand = true;
        }

        return true;
    }

    private static bool TrySetChannel(string? channelValue, ParseState state, out string? error)
    {
        if (!ReleaseChannelParser.TryParse(channelValue, out ReleaseChannel parsedChannel))
        {
            error = $"Unknown channel '{channelValue}'. Use 'stable' or 'beta'.";
            return false;
        }

        state.Channel = parsedChannel;
        error = null;
        return true;
    }

    private static bool TryReadValue(
        string[] args,
        ref int index,
        string flag,
        out string? value,
        out string? error)
    {
        if (index + 1 >= args.Length || string.IsNullOrWhiteSpace(args[index + 1]))
        {
            value = null;
            error = $"{flag} requires a value.";
            return false;
        }

        value = args[++index];
        error = null;
        return true;
    }

    private sealed class ParseState
    {
        public UpdaterCommand Command;
        public bool HasExplicitCommand;
        public ReleaseChannel? Channel;
        public bool ForceZip;
        public bool ForceInstall;
        public bool AssumeYes;
        public bool Silent;
        public bool CloseHost;
        public bool RelaunchHost;
        public string? ModuleDirectory;
        public string? InstallDirectory;
        public string? MetadataVersionTag;

        public bool TrySetCommand(UpdaterCommand target, out string? error)
        {
            if (HasExplicitCommand && Command != target)
            {
                error = "Choose only one of --check, --update, or --version.";
                return false;
            }

            Command = target;
            HasExplicitCommand = true;
            error = null;
            return true;
        }

        public UpdaterOptions Build() =>
            new(
                Command,
                Channel,
                ForceZip,
                ForceInstall,
                AssumeYes,
                Silent,
                CloseHost,
                RelaunchHost,
                ModuleDirectory,
                InstallDirectory,
                MetadataVersionTag);
    }
}
