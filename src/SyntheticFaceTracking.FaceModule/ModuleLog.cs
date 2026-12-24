using Microsoft.Extensions.Logging;
using SyntheticFaceTracking.Recorder;

namespace SyntheticFaceTracking.FaceModule;

internal sealed partial class ModuleLog : IAudioLog
{
    private readonly ILogger _logger;

    public ModuleLog(ILogger logger)
    {
        _logger = logger;
    }

    public void Info(string message) => LogInfo(_logger, message);

    public void Warn(string message) => LogWarn(_logger, message);

    [LoggerMessage(Level = LogLevel.Information, Message = "[Synthetic Face Tracking] {Text}")]
    private static partial void LogInfo(ILogger logger, string text);

    [LoggerMessage(Level = LogLevel.Warning, Message = "[Synthetic Face Tracking] {Text}")]
    private static partial void LogWarn(ILogger logger, string text);
}
