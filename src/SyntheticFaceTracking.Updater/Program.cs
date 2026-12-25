namespace SyntheticFaceTracking.Updater;

internal static class Program
{
    public static async Task<int> Main(string[] args)
    {
        AppDomain.CurrentDomain.UnhandledException += (_, eventArgs) =>
            Console.Error.WriteLine($"crash: {eventArgs.ExceptionObject}");
        TaskScheduler.UnobservedTaskException += (_, eventArgs) =>
            Console.Error.WriteLine($"unobserved task error: {eventArgs.Exception}");

        if (!CommandLine.TryParse(args, out UpdaterOptions? options, out string? parseError) || options is null)
        {
            ConsoleUpdater.AttachIfInteractive();
            await Console.Error.WriteLineAsync(parseError ?? "Invalid arguments.");
            return ConsoleUpdater.ExitUsage;
        }

        InstallState state = InstallStateReader.Read(
            options.ModuleDirectoryOverride,
            options.InstallDirectoryOverride);

        using var cts = new CancellationTokenSource();
        if (options.Command == UpdaterCommand.Gui)
        {
            return await RunGuiOnStaThreadAsync(options, state, cts.Token);
        }

        ConsoleUpdater.AttachIfInteractive();
        void OnCancelKeyPress(object? _, ConsoleCancelEventArgs eventArgs)
        {
            eventArgs.Cancel = true;
            cts.Cancel();
        }

        Console.CancelKeyPress += OnCancelKeyPress;
        try
        {
            return await ConsoleUpdater.RunAsync(options, state, Console.Out, Console.Error, Console.In, cts.Token);
        }
        finally
        {
            Console.CancelKeyPress -= OnCancelKeyPress;
        }
    }

    private static async Task<int> RunGuiOnStaThreadAsync(
        UpdaterOptions options,
        InstallState state,
        CancellationToken cancellationToken)
    {
        var completion = new TaskCompletionSource<int>(TaskCreationOptions.RunContinuationsAsynchronously);
        using CancellationTokenRegistration registration = cancellationToken.Register(
            () => completion.TrySetCanceled(cancellationToken));
        var thread = new Thread(() =>
        {
            using var gui = new GuiUpdater(options, state);
            completion.TrySetResult(gui.Run());
        });
        thread.SetApartmentState(ApartmentState.STA);
        thread.IsBackground = false;
        thread.Start();
        return await completion.Task;
    }
}
