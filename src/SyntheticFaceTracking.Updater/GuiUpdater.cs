using System.ComponentModel;
using System.Diagnostics;
using System.Globalization;
using System.Text.Json;

namespace SyntheticFaceTracking.Updater;

internal sealed class GuiUpdater : IDisposable
{
    private const string DialogTitle = "Synthetic Face Tracking Updater";
    private const int IdUpdateNow = 101;
    private const int IdSwitchChannel = 102;
    private const int IdCloseHost = 103;
    private const int IdRetry = 104;
    private const int IdLaunchHost = 105;

    private readonly UpdaterOptions _options;
    private readonly InstallState _state;
    private readonly ReleaseClient _client;
    private ReleaseChannel _channel;
    private bool _allowChannelSwitch;
    private string? _relaunchHostPath;
    private TaskDialogSession? _session;

    public GuiUpdater(UpdaterOptions options, InstallState state)
    {
        _options = options;
        _state = state;
        _channel = options.ChannelOverride ?? state.InstalledChannel;
        _allowChannelSwitch = options.ForceInstall
            || (options.ChannelOverride is ReleaseChannel requested && requested != state.InstalledChannel);
        string agentVersion = state.UpdaterVersion?.DisplayText ?? "0.0.0";
        _client = new ReleaseClient(agentVersion);
    }

    public int Run()
    {
        TaskDialogPage initialPage = BuildCheckingPage();
        using var session = new TaskDialogSession(initialPage);
        _session = session;
        try
        {
            _ = session.Show();
            return 0;
        }
        finally
        {
            _session = null;
        }
    }

    public void Dispose()
    {
        _session?.Dispose();
        _session = null;
        _client.Dispose();
    }

    private TaskDialogPage BuildCheckingPage()
    {
        string channelName = ReleaseChannelParser.Format(_channel);
        return new TaskDialogPage(
            DialogTitle,
            "Checking for updates",
            $"Checking GitHub Releases on the {channelName} channel...",
            [],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            MarqueeProgressBar: true,
            OnEnteredAsync: CheckAsync);
    }

    private async Task CheckAsync(CancellationToken cancellationToken)
    {
        try
        {
            IReadOnlyList<GithubRelease> releases = await _client.FetchReleasesAsync(cancellationToken);
            bool preferSetup = _state.IsSetupInstall && !_options.ForceZip;
            bool allowSameOrOlder = _allowChannelSwitch || !_state.ModuleFilesPresent;
            UpdatePlan? plan = ReleaseSelector.Select(
                releases,
                _state.InstalledVersion,
                _channel,
                preferSetup,
                allowSameOrOlder);

            if (plan is null)
            {
                _session?.NavigateTo(BuildUpToDatePage());
                return;
            }

            if (_allowChannelSwitch
                && _state.ModuleFilesPresent
                && _state.InstalledVersion is ReleaseVersion current
                && current == plan.Version
                && _channel == _state.InstalledChannel)
            {
                _session?.NavigateTo(BuildUpToDatePage());
                return;
            }

            _session?.NavigateTo(BuildUpdateAvailablePage(plan));
        }
        catch (OperationCanceledException)
        {
            Trace.WriteLine("Update check canceled.");
        }
        catch (Exception ex) when (ex is HttpRequestException or JsonException or InvalidDataException or IOException)
        {
            _session?.NavigateTo(BuildErrorPage(
                "Could not check for updates",
                "Check your internet connection and try again.",
                ex.Message,
                () => _session?.NavigateTo(BuildCheckingPage())));
        }
    }

    private TaskDialogPage BuildUpToDatePage()
    {
        string currentText = _state.InstalledVersion?.DisplayText ?? "not installed";
        string currentChannel = ReleaseChannelParser.Format(_channel);
        ReleaseChannel otherChannel = _channel == ReleaseChannel.Beta ? ReleaseChannel.Stable : ReleaseChannel.Beta;
        string otherLabel = otherChannel == ReleaseChannel.Beta
            ? "Check beta channel"
            : "Switch to stable channel";
        string mainText = _state.ModuleFilesPresent
            ? "Synthetic Face Tracking is up to date"
            : $"No {currentChannel} release found";
        string contentText = _state.ModuleFilesPresent
            ? $"Installed version: {currentText} ({currentChannel} channel)."
            : $"No matching release was found on the {currentChannel} channel.";

        return new TaskDialogPage(
            DialogTitle,
            mainText,
            contentText,
            [new TaskDialogPageButton(IdSwitchChannel, otherLabel)],
            CommonButtons: NativeMethods.TdcbfOkButton,
            DefaultButton: NativeMethods.IdOk,
            OnButtonClicked: buttonId =>
            {
                if (buttonId != IdSwitchChannel)
                {
                    return false;
                }

                _channel = otherChannel;
                _allowChannelSwitch = true;
                _session?.NavigateTo(BuildCheckingPage());
                return true;
            });
    }

    private TaskDialogPage BuildUpdateAvailablePage(UpdatePlan plan)
    {
        string actionLabel = _state.ModuleFilesPresent ? "Update now" : "Install now";
        string instruction = !_state.ModuleFilesPresent
            ? $"Install Synthetic Face Tracking {plan.TagName}"
            : _allowChannelSwitch && _state.InstalledVersion is ReleaseVersion installed && plan.Version <= installed
                ? $"Switch to Synthetic Face Tracking {plan.TagName}"
                : $"Synthetic Face Tracking {plan.TagName} is available";

        string installedSummary = _state.InstalledVersion is ReleaseVersion current
            ? $"Installed version: {current.DisplayText}."
            : "Synthetic Face Tracking is not installed in VRCFaceTracking yet.";

        string content = plan.ReleasePageUrl is not null
            ? $"{installedSummary}\n\n<a href=\"{plan.ReleasePageUrl.AbsoluteUri}\">View release notes on GitHub</a>"
            : installedSummary;

        return new TaskDialogPage(
            DialogTitle,
            instruction,
            content,
            [new TaskDialogPageButton(IdUpdateNow, actionLabel)],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            DefaultButton: IdUpdateNow,
            OnButtonClicked: buttonId =>
            {
                if (buttonId != IdUpdateNow)
                {
                    return false;
                }

                StartOrWaitForHost(plan, downloadedPath: null, downloadedManifest: null);
                return true;
            });
    }

    private void StartOrWaitForHost(UpdatePlan plan, string? downloadedPath, IntegrityManifest? downloadedManifest)
    {
        if (HostProcessControl.IsHostRunning())
        {
            _session?.NavigateTo(BuildHostRunningPage(plan, downloadedPath, downloadedManifest, stillRunningWarning: false));
            return;
        }

        if (downloadedPath is not null && downloadedManifest is not null)
        {
            _session?.NavigateTo(BuildApplyingPage(plan, downloadedPath, downloadedManifest));
            return;
        }

        _session?.NavigateTo(BuildDownloadingPage(plan));
    }

    private TaskDialogPage BuildHostRunningPage(
        UpdatePlan plan,
        string? downloadedPath,
        IntegrityManifest? downloadedManifest,
        bool stillRunningWarning)
    {
        string content = stillRunningWarning
            ? "VRCFaceTracking did not exit in time. Close it manually, then choose Check again."
            : "VRCFaceTracking is currently running and locks the module files.";

        return new TaskDialogPage(
            DialogTitle,
            "Close VRCFaceTracking to continue",
            content,
            [
                new TaskDialogPageButton(
                    IdCloseHost,
                    "Close VRCFaceTracking and continue\nCloses VRCFaceTracking now so the update can finish."),
                new TaskDialogPageButton(
                    IdRetry,
                    "Check again\nChoose this after closing VRCFaceTracking yourself."),
            ],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            DefaultButton: IdCloseHost,
            UseCommandLinks: true,
            OnButtonClicked: buttonId =>
            {
                if (buttonId == IdCloseHost)
                {
                    _session?.NavigateTo(BuildClosingHostPage(plan, downloadedPath, downloadedManifest));
                    return true;
                }

                if (buttonId == IdRetry)
                {
                    StartOrWaitForHost(plan, downloadedPath, downloadedManifest);
                    return true;
                }

                return false;
            });
    }

    private TaskDialogPage BuildClosingHostPage(
        UpdatePlan plan,
        string? downloadedPath,
        IntegrityManifest? downloadedManifest) =>
        new(
            DialogTitle,
            "Closing VRCFaceTracking",
            "Waiting for VRCFaceTracking and its modules to exit...",
            [],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            MarqueeProgressBar: true,
            OnEnteredAsync: async cancellationToken =>
            {
                (bool closed, string? hostExe) = await HostProcessControl.CloseHostGracefullyAsync(
                    TimeSpan.FromSeconds(15),
                    cancellationToken);
                if (!string.IsNullOrWhiteSpace(hostExe))
                {
                    _relaunchHostPath = hostExe;
                }

                if (!closed)
                {
                    _session?.NavigateTo(BuildHostRunningPage(plan, downloadedPath, downloadedManifest, stillRunningWarning: true));
                    return;
                }

                if (downloadedPath is not null && downloadedManifest is not null)
                {
                    _session?.NavigateTo(BuildApplyingPage(plan, downloadedPath, downloadedManifest));
                    return;
                }

                _session?.NavigateTo(BuildDownloadingPage(plan));
            });

    private TaskDialogPage BuildDownloadingPage(UpdatePlan plan) =>
        new(
            DialogTitle,
            $"Downloading {plan.TagName}",
            $"Fetching checksum manifest for {plan.PackageAssetName}...",
            [],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            ShowProgressBar: true,
            OnEnteredAsync: cancellationToken => DownloadAndApplyAsync(plan, cancellationToken));

    private async Task DownloadAndApplyAsync(UpdatePlan plan, CancellationToken cancellationToken)
    {
        try
        {
            long lastPercent = -1;
            (string packagePath, IntegrityManifest manifest) = await _client.DownloadVerifiedPackageAsync(
                plan,
                _state.StagingDirectory,
                (received, total) =>
                {
                    int percent = total > 0 ? (int)Math.Clamp(received * 100L / total, 0, 100) : 0;
                    if (percent == lastPercent && received < total)
                    {
                        return;
                    }

                    lastPercent = percent;
                    double receivedMb = received / 1048576.0;
                    double totalMb = total / 1048576.0;
                    string status = string.Create(
                        CultureInfo.InvariantCulture,
                        $"Downloading {plan.PackageAssetName} ({receivedMb:0.0} / {totalMb:0.0} MiB)...");
                    _session?.UpdateProgress(percent, status);
                },
                cancellationToken);

            if (HostProcessControl.IsHostRunning())
            {
                _session?.NavigateTo(BuildHostRunningPage(plan, packagePath, manifest, stillRunningWarning: false));
                return;
            }

            await ApplyPackageAsync(plan, packagePath, manifest, cancellationToken);
        }
        catch (OperationCanceledException)
        {
            Trace.WriteLine("Update download canceled.");
        }
        catch (Exception ex) when (ex is HttpRequestException or InvalidDataException or IOException or UnauthorizedAccessException or Win32Exception or InvalidOperationException)
        {
            _session?.NavigateTo(BuildErrorPage(
                "Update failed",
                "The download or verification did not complete.",
                ex.Message,
                () => StartOrWaitForHost(plan, downloadedPath: null, downloadedManifest: null)));
        }
    }

    private TaskDialogPage BuildApplyingPage(UpdatePlan plan, string packagePath, IntegrityManifest manifest) =>
        new(
            DialogTitle,
            $"Installing {plan.TagName}",
            "Applying verified files...",
            [],
            CommonButtons: NativeMethods.TdcbfCancelButton,
            MarqueeProgressBar: true,
            OnEnteredAsync: async cancellationToken =>
            {
                try
                {
                    await ApplyPackageAsync(plan, packagePath, manifest, cancellationToken);
                }
                catch (OperationCanceledException)
                {
                    Trace.WriteLine("Update install canceled.");
                }
                catch (Exception ex) when (ex is InvalidDataException or IOException or UnauthorizedAccessException or Win32Exception or InvalidOperationException)
                {
                    _session?.NavigateTo(BuildErrorPage(
                        "Update failed",
                        "Could not install the verified update.",
                        ex.Message,
                        () => StartOrWaitForHost(plan, packagePath, manifest)));
                }
            });

    private async Task ApplyPackageAsync(
        UpdatePlan plan,
        string packagePath,
        IntegrityManifest manifest,
        CancellationToken cancellationToken)
    {
        if (plan.PackageKind == UpdatePackageKind.Setup)
        {
            _session?.UpdateText($"Starting installer for {plan.TagName}...", $"Installing {plan.TagName}");
            string? hostToRelaunch = _relaunchHostPath ?? HostProcessControl.FindInstalledHostExecutable();
            using Process setup = SetupLauncher.Start(
                packagePath,
                silent: false,
                waitProcessId: Environment.ProcessId,
                installDirectory: _state.InstallDirectory,
                moduleDirectory: _options.ModuleDirectoryOverride,
                relaunchHostPath: hostToRelaunch);
            _session?.RequestClose();
            return;
        }

        _session?.UpdateProgress(100, "Verifying and installing module files...", $"Installing {plan.TagName}");
        await ModuleZipInstaller.InstallAsync(packagePath, manifest, _state.ModuleDirectory, cancellationToken);
        TryUpdateMetadataAfterZip(plan);
        InstallStateReader.DeleteTempFileIfPresent(packagePath);
        _session?.NavigateTo(BuildFinishedZipPage(plan));
    }

    private void TryUpdateMetadataAfterZip(UpdatePlan plan)
    {
        if (!_state.IsSetupInstall)
        {
            return;
        }

        try
        {
            InstallStateReader.WriteMetadataAtomic(
                _state.InstallDirectory,
                new InstallMetadata(
                    plan.Version.DisplayText,
                    ReleaseChannelParser.Format(plan.TargetChannel),
                    InstallStateReader.ModuleId,
                    _state.ModuleDirectory,
                    _state.InstallDirectory));
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
        {
            Trace.WriteLine($"Could not update install metadata: {ex.Message}");
        }
    }

    private TaskDialogPage BuildFinishedZipPage(UpdatePlan plan)
    {
        string? hostExe = _relaunchHostPath ?? HostProcessControl.FindInstalledHostExecutable();
        IReadOnlyList<TaskDialogPageButton> buttons = hostExe is not null
            ? [new TaskDialogPageButton(IdLaunchHost, "Start VRCFaceTracking")]
            : [];

        return new TaskDialogPage(
            DialogTitle,
            $"Installed {plan.TagName}",
            "Your settings in %APPDATA%\\VRCFaceTracking\\SyntheticFaceTracking were left in place.",
            buttons,
            CommonButtons: NativeMethods.TdcbfCloseButton,
            DefaultButton: hostExe is not null ? IdLaunchHost : NativeMethods.IdClose,
            OnButtonClicked: buttonId =>
            {
                if (buttonId == IdLaunchHost && hostExe is not null)
                {
                    _ = HostProcessControl.TryLaunchHost(hostExe);
                }

                return false;
            });
    }

    private static TaskDialogPage BuildErrorPage(
        string instruction,
        string content,
        string details,
        Action retryAction) =>
        new(
            DialogTitle,
            instruction,
            content,
            [new TaskDialogPageButton(IdRetry, "Retry")],
            CommonButtons: NativeMethods.TdcbfCloseButton,
            DefaultButton: NativeMethods.IdClose,
            ExpandedInformation: details,
            OnButtonClicked: buttonId =>
            {
                if (buttonId == IdRetry)
                {
                    retryAction();
                    return true;
                }

                return false;
            });
}
