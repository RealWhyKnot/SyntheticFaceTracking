using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace SyntheticFaceTracking.Updater;

internal static class ConsoleUpdater
{
    public const int ExitOk = 0;
    public const int ExitError = 1;
    public const int ExitUsage = 2;
    public const int ExitHostRunning = 5;
    public const int ExitUpdateAvailable = 10;

    public static void AttachIfInteractive()
    {
        if (OperatingSystem.IsWindows() && !Console.IsOutputRedirected && !Console.IsErrorRedirected)
        {
            _ = NativeMethods.AttachConsole(NativeMethods.AttachParentProcess);
        }
    }

    public static async Task<int> RunAsync(
        UpdaterOptions options,
        InstallState state,
        TextWriter output,
        TextWriter error,
        TextReader input,
        CancellationToken cancellationToken)
    {
        if (options.Command == UpdaterCommand.Help)
        {
            await output.WriteLineAsync(CommandLine.UsageText);
            return ExitOk;
        }

        if (options.Command == UpdaterCommand.Version)
        {
            await WriteVersionAsync(options, state, output, cancellationToken);
            return ExitOk;
        }

        if (options.Command == UpdaterCommand.WriteMetadata)
        {
            return await WriteInstallMetadataAsync(options, state, error, cancellationToken);
        }

        string agentVersion = state.UpdaterVersion?.DisplayText ?? "0.0.0";
        using var client = new ReleaseClient(agentVersion);
        return await RunWithClientAsync(
            options,
            state,
            client,
            output,
            error,
            input,
            HostProcessControl.IsHostRunning,
            cancellationToken);
    }

    internal static async Task<int> RunWithClientAsync(
        UpdaterOptions options,
        InstallState state,
        ReleaseClient client,
        TextWriter output,
        TextWriter error,
        TextReader input,
        Func<bool> isHostRunning,
        CancellationToken cancellationToken)
    {
        ReleaseChannel channel = options.ChannelOverride ?? state.InstalledChannel;
        (UpdatePlan? plan, int fetchStatus) = await FetchPlanAsync(options, state, channel, client, error, cancellationToken);
        if (fetchStatus != ExitOk)
        {
            return fetchStatus;
        }

        if (plan is null || IsAlreadyOnTarget(options, state, channel, plan))
        {
            string installedText = state.InstalledVersion?.DisplayText ?? "not installed";
            await output.WriteLineAsync(
                $"Up to date ({installedText}, {ReleaseChannelParser.Format(channel)} channel).");
            return ExitOk;
        }

        if (options.Command == UpdaterCommand.Check)
        {
            string currentText = state.InstalledVersion?.DisplayText ?? "not installed";
            await output.WriteLineAsync(
                $"Update available: {plan.TagName} (installed: {currentText}, channel: {ReleaseChannelParser.Format(channel)}, package: {plan.PackageAssetName})");
            return ExitUpdateAvailable;
        }

        if (!await ConfirmInstallAsync(options, plan, output, input, cancellationToken))
        {
            return ExitOk;
        }

        (int hostStatus, string? closedHostPath) = await PrepareHostAsync(
            options,
            isHostRunning,
            output,
            error,
            cancellationToken);
        return hostStatus != ExitOk
            ? hostStatus
            : await DownloadAndApplyAsync(options, state, client, plan, closedHostPath, output, error, cancellationToken);
    }

    private static async Task<int> WriteInstallMetadataAsync(
        UpdaterOptions options,
        InstallState state,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        string? versionText = options.MetadataVersionTag ?? state.UpdaterVersion?.DisplayText;
        if (!ReleaseVersion.TryParse(versionText, out ReleaseVersion parsedVersion))
        {
            await error.WriteLineAsync($"Invalid version '{versionText ?? string.Empty}'.".AsMemory(), cancellationToken);
            return ExitUsage;
        }

        ReleaseChannel channel = options.ChannelOverride
            ?? (parsedVersion.IsBeta ? ReleaseChannel.Beta : ReleaseChannel.Stable);
        string installDir = state.InstallDirectory;
        string moduleDir = state.ModuleDirectory;

        try
        {
            InstallStateReader.WriteMetadataAtomic(
                installDir,
                new InstallMetadata(
                    parsedVersion.DisplayText,
                    ReleaseChannelParser.Format(channel),
                    InstallStateReader.ModuleId,
                    moduleDir,
                    installDir));
            return ExitOk;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            await error.WriteLineAsync($"Could not write install metadata: {ex.Message}".AsMemory(), cancellationToken);
            return ExitError;
        }
    }

    private static async Task WriteVersionAsync(
        UpdaterOptions options,
        InstallState state,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        string updaterVer = state.UpdaterVersion?.DisplayText ?? "unknown";
        string moduleVer = state.InstalledVersion?.DisplayText ?? "not installed";
        string channel = ReleaseChannelParser.Format(options.ChannelOverride ?? state.InstalledChannel);
        await output.WriteLineAsync($"Updater: {updaterVer}".AsMemory(), cancellationToken);
        await output.WriteLineAsync($"Module:  {moduleVer}".AsMemory(), cancellationToken);
        await output.WriteLineAsync($"Channel: {channel}".AsMemory(), cancellationToken);
        await output.WriteLineAsync($"Folder:  {state.ModuleDirectory}".AsMemory(), cancellationToken);
    }

    private static async Task<(UpdatePlan? Plan, int Status)> FetchPlanAsync(
        UpdaterOptions options,
        InstallState state,
        ReleaseChannel channel,
        ReleaseClient client,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        bool preferSetup = state.IsSetupInstall && !options.ForceZip;
        bool allowSameOrOlder = options.ForceInstall
            || !state.ModuleFilesPresent
            || (options.ChannelOverride is ReleaseChannel requested && requested != state.InstalledChannel);

        try
        {
            IReadOnlyList<GithubRelease> releases = await client.FetchReleasesAsync(cancellationToken);
            UpdatePlan? plan = ReleaseSelector.Select(
                releases,
                state.InstalledVersion,
                channel,
                preferSetup,
                allowSameOrOlder);
            return (plan, ExitOk);
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or InvalidDataException or IOException)
        {
            await error.WriteLineAsync($"Update check failed: {ex.Message}");
            return (null, ExitError);
        }
    }

    private static bool IsAlreadyOnTarget(
        UpdaterOptions options,
        InstallState state,
        ReleaseChannel channel,
        UpdatePlan plan) =>
        !options.ForceInstall
        && state.ModuleFilesPresent
        && state.InstalledVersion is ReleaseVersion installed
        && installed == plan.Version
        && channel == state.InstalledChannel;

    private static async Task<bool> ConfirmInstallAsync(
        UpdaterOptions options,
        UpdatePlan plan,
        TextWriter output,
        TextReader input,
        CancellationToken cancellationToken)
    {
        if (options.AssumeYes || Console.IsInputRedirected)
        {
            return true;
        }

        await output.WriteAsync($"Install {plan.TagName} ({plan.PackageAssetName})? [Y/n] ");
        string? answer = await input.ReadLineAsync(cancellationToken);
        if (!string.IsNullOrWhiteSpace(answer)
            && !answer.StartsWith('y')
            && !answer.StartsWith('Y'))
        {
            await output.WriteLineAsync("Canceled.");
            return false;
        }

        return true;
    }

    private static async Task<(int Status, string? ClosedHostPath)> PrepareHostAsync(
        UpdaterOptions options,
        Func<bool> isHostRunning,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        if (!isHostRunning())
        {
            return (ExitOk, null);
        }

        if (!options.CloseHost)
        {
            await error.WriteLineAsync("VRCFaceTracking is running. Close it first or pass --close-host.");
            return (ExitHostRunning, null);
        }

        await output.WriteLineAsync("Closing VRCFaceTracking...");
        (bool closed, string? hostExe) = await HostProcessControl.CloseHostGracefullyAsync(
            TimeSpan.FromSeconds(15),
            cancellationToken);
        if (!closed)
        {
            await error.WriteLineAsync("VRCFaceTracking did not exit within 15 seconds.");
            return (ExitHostRunning, hostExe);
        }

        return (ExitOk, hostExe);
    }

    private static async Task<int> DownloadAndApplyAsync(
        UpdaterOptions options,
        InstallState state,
        ReleaseClient client,
        UpdatePlan plan,
        string? closedHostPath,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        try
        {
            await output.WriteLineAsync($"Downloading and verifying {plan.PackageAssetName}...");
            (string packagePath, IntegrityManifest manifest) = await client.DownloadVerifiedPackageAsync(
                plan,
                state.StagingDirectory,
                onProgress: null,
                cancellationToken);

            int applyStatus = plan.PackageKind == UpdatePackageKind.Setup
                ? await RunSetupAsync(options, state, plan, packagePath, output, error, cancellationToken)
                : await RunZipInstallAsync(state, plan, packagePath, manifest, output, cancellationToken);
            if (applyStatus != ExitOk)
            {
                return applyStatus;
            }

            await output.WriteLineAsync($"Updated to {plan.TagName}.");
            if (options.RelaunchHost)
            {
                string? hostPath = closedHostPath ?? HostProcessControl.FindInstalledHostExecutable();
                if (hostPath is not null)
                {
                    _ = HostProcessControl.TryLaunchHost(hostPath);
                }
            }

            return ExitOk;
        }
        catch (Exception ex) when (ex is HttpRequestException or InvalidDataException or IOException or UnauthorizedAccessException or Win32Exception or InvalidOperationException)
        {
            await error.WriteLineAsync($"Update failed: {ex.Message}");
            return ExitError;
        }
    }

    private static async Task<int> RunSetupAsync(
        UpdaterOptions options,
        InstallState state,
        UpdatePlan plan,
        string packagePath,
        TextWriter output,
        TextWriter error,
        CancellationToken cancellationToken)
    {
        await output.WriteLineAsync($"Running {plan.PackageAssetName}...");
        using Process setup = SetupLauncher.Start(
            packagePath,
            silent: true,
            waitProcessId: 0,
            installDirectory: state.InstallDirectory,
            moduleDirectory: options.ModuleDirectoryOverride,
            relaunchHostPath: null);
        using var setupTimeout = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        setupTimeout.CancelAfter(TimeSpan.FromMinutes(5));
        await setup.WaitForExitAsync(setupTimeout.Token);
        if (setup.ExitCode == 0)
        {
            InstallStateReader.DeleteTempFileIfPresent(packagePath);
            return ExitOk;
        }

        await error.WriteLineAsync(
            string.Create(CultureInfo.InvariantCulture, $"Installer exited with code {setup.ExitCode}."));
        return setup.ExitCode == ExitHostRunning ? ExitHostRunning : ExitError;
    }

    private static async Task<int> RunZipInstallAsync(
        InstallState state,
        UpdatePlan plan,
        string packagePath,
        IntegrityManifest manifest,
        TextWriter output,
        CancellationToken cancellationToken)
    {
        await output.WriteLineAsync($"Installing {plan.TagName} to {state.ModuleDirectory}...");
        await ModuleZipInstaller.InstallAsync(packagePath, manifest, state.ModuleDirectory, cancellationToken);
        if (state.IsSetupInstall)
        {
            InstallStateReader.WriteMetadataAtomic(
                state.InstallDirectory,
                new InstallMetadata(
                    plan.Version.DisplayText,
                    ReleaseChannelParser.Format(plan.TargetChannel),
                    InstallStateReader.ModuleId,
                    state.ModuleDirectory,
                    state.InstallDirectory));
        }

        InstallStateReader.DeleteTempFileIfPresent(packagePath);
        return ExitOk;
    }
}
