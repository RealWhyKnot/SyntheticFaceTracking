using System.Text.Json;
using SyntheticFaceTracking.FaceModule.Eye;

namespace SyntheticFaceTracking.FaceModule;

internal sealed record ModuleSettings(
    string? Microphone,
    bool? EyeTracking = null,
    string? EyeTargetWindow = null,
    float? EyeSensitivity = null,
    bool? EyeIdleLook = null,
    float? ExpressionStrength = null,
    bool? MouthTracking = null,
    bool? EyeVrViewPrompt = null)
{
    private const long MaxSettingsBytes = 64 * 1024;

    public static string Folder { get; } = BuildFolder();

    public bool MouthTrackingEnabled => MouthTracking ?? true;

    public bool EyeTrackingEnabled => EyeTracking ?? true;

    public float ClampedEyeSensitivity =>
        EyeSensitivity is float value && float.IsFinite(value)
            ? Math.Clamp(value, 0.25f, 2.0f)
            : 1.0f;

    public bool EyeIdleLookEnabled => EyeIdleLook ?? true;

    public bool EyeVrViewPromptEnabled => EyeVrViewPrompt ?? true;

    public bool IsEyeVrViewPromptExplicitlyEnabled => EyeVrViewPrompt == true;

    public bool IsVrViewPromptDismissed(VrViewPromptState state) =>
        !IsEyeVrViewPromptExplicitlyEnabled && state.VrViewPromptDismissed;

    public float ClampedExpressionStrength =>
        ExpressionStrength is float value && float.IsFinite(value)
            ? Math.Clamp(value, 0.5f, 2.0f)
            : 1.0f;

    public static ModuleSettings Load(string folder, out string? problem)
    {
        problem = null;
        if (string.IsNullOrWhiteSpace(folder) || !Path.IsPathRooted(folder))
        {
            return new ModuleSettings(Microphone: null);
        }

        string path = Path.Combine(folder, "settings.json");
        if (!File.Exists(path))
        {
            return new ModuleSettings(Microphone: null);
        }

        try
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite);
            if (file.Length > MaxSettingsBytes)
            {
                problem = $"ignoring {path}: file exceeds {MaxSettingsBytes} bytes";
                return new ModuleSettings(Microphone: null);
            }

            return JsonSerializer.Deserialize(file, ModelJsonContext.Default.ModuleSettings) ?? new ModuleSettings(Microphone: null);
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException or NotSupportedException)
        {
            problem = $"ignoring {path}: {ex.Message}";
            return new ModuleSettings(Microphone: null);
        }
    }

    private static string BuildFolder()
    {
        string appData = Environment.GetFolderPath(Environment.SpecialFolder.ApplicationData);
        return string.IsNullOrWhiteSpace(appData)
            ? string.Empty
            : Path.Combine(appData, "VRCFaceTracking", "SyntheticFaceTracking");
    }
}
