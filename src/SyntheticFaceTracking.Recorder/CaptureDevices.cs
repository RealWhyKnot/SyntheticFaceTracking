using System.Runtime.InteropServices;
using NAudio.CoreAudioApi;

namespace SyntheticFaceTracking.Recorder;

internal static class CaptureDevices
{
    public static IReadOnlyList<CaptureDeviceInfo> List()
    {
        using var enumerator = new MMDeviceEnumerator();
        string communicationsId = DefaultId(enumerator, Role.Communications);
        string consoleId = DefaultId(enumerator, Role.Console);
        var result = new List<CaptureDeviceInfo>();
        foreach (MMDevice device in enumerator.EnumerateAudioEndPoints(DataFlow.Capture, DeviceState.Active))
        {
            using (device)
            {
                string id = TryGetId(device);
                string friendlyName = TryGetFriendlyName(device);
                if (friendlyName.Length == 0)
                {
                    continue;
                }

                result.Add(new CaptureDeviceInfo(
                    id,
                    friendlyName,
                    string.Equals(id, communicationsId, StringComparison.Ordinal),
                    string.Equals(id, consoleId, StringComparison.Ordinal)));
            }
        }

        return result;
    }

    public static MMDevice? Resolve(string? nameFilter)
    {
        using var enumerator = new MMDeviceEnumerator();
        if (string.IsNullOrWhiteSpace(nameFilter))
        {
            return DefaultDevice(enumerator, Role.Communications) ?? DefaultDevice(enumerator, Role.Console);
        }

        MMDevice? match = null;
        foreach (MMDevice device in enumerator.EnumerateAudioEndPoints(DataFlow.Capture, DeviceState.Active))
        {
            if (match is null && TryGetFriendlyName(device).Contains(nameFilter, StringComparison.OrdinalIgnoreCase))
            {
                match = device;
                continue;
            }

            device.Dispose();
        }

        return match;
    }

    public static string TryGetFriendlyName(MMDevice device)
    {
        try
        {
            return device.FriendlyName;
        }
        catch (COMException)
        {
            return TryGetId(device);
        }
    }

    private static string TryGetId(MMDevice device)
    {
        try
        {
            return device.ID;
        }
        catch (COMException)
        {
            return string.Empty;
        }
    }

    private static MMDevice? DefaultDevice(MMDeviceEnumerator enumerator, Role role) =>
        enumerator.HasDefaultAudioEndpoint(DataFlow.Capture, role)
            ? enumerator.GetDefaultAudioEndpoint(DataFlow.Capture, role)
            : null;

    private static string DefaultId(MMDeviceEnumerator enumerator, Role role)
    {
        using MMDevice? device = DefaultDevice(enumerator, role);
        return device is null ? string.Empty : TryGetId(device);
    }
}
