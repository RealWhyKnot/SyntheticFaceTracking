namespace SyntheticFaceTracking.Updater;

internal sealed record TaskDialogPage(
    string Title,
    string MainInstruction,
    string Content,
    IReadOnlyList<TaskDialogPageButton> Buttons,
    uint CommonButtons = NativeMethods.TdcbfCancelButton,
    int DefaultButton = 0,
    bool UseCommandLinks = false,
    bool ShowProgressBar = false,
    bool MarqueeProgressBar = false,
    string? ExpandedInformation = null,
    string? Footer = null,
    Func<int, bool>? OnButtonClicked = null,
    Func<CancellationToken, Task>? OnEnteredAsync = null);
