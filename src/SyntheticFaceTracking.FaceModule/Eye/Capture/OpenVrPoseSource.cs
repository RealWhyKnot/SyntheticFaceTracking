using System.Diagnostics;
using System.Runtime.InteropServices;
using System.Text.Json;

namespace SyntheticFaceTracking.FaceModule.Eye.Capture;

internal sealed unsafe class OpenVrPoseSource : IOpenVrPoseSource
{
    private const int VrApplicationBackground = 3;
    private const int TrackingUniverseStanding = 1;
    private const int TrackedControllerRoleLeftHand = 1;
    private const int TrackedControllerRoleRightHand = 2;
    private const int MaxTrackedDevices = 64;
    private const uint InvalidDeviceIndex = 0xFFFFFFFFu;
    private const string IvRSystemFnTable022 = "FnTable:IVRSystem_022";
    private const string IvRSettingsFnTable003 = "FnTable:IVRSettings_003";

    private const int SlotGetDeviceToAbsoluteTrackingPose = 11;
    private const int SlotGetTrackedDeviceIndexForControllerRole = 17;
    private const int SlotSettingsSetBool = 1;
    private const int SlotSettingsGetBool = 5;

    private static readonly TimeSpan ProbeInterval = TimeSpan.FromSeconds(3);
    private static readonly TimeSpan DisconnectTimeout = TimeSpan.FromSeconds(5);

    private readonly Lock _gate = new();
    private readonly TimeProvider _time;
    private readonly TrackedDevicePose[] _poses = new TrackedDevicePose[MaxTrackedDevices];

    private nint _libraryHandle;
    private nint _vrSystemFnTable;
    private delegate* unmanaged[Cdecl]<out int, int, nint> _vrInitInternal;
    private delegate* unmanaged[Cdecl]<void> _vrShutdownInternal;
    private delegate* unmanaged[Cdecl]<nint, out int, nint> _vrGetGenericInterface;
    private delegate* unmanaged[Stdcall]<int, float, TrackedDevicePose*, uint, void> _getPoses;
    private delegate* unmanaged[Stdcall]<int, uint> _getRoleIndex;

    private bool _ownsInit;
    private bool _disposed;
    private long _nextProbeAt;
    private long _lastValidHmdAt;

    public OpenVrPoseSource(TimeProvider time)
    {
        _time = time;
    }

    public OpenVrPose Sample(int windowWidth, int windowHeight)
    {
        lock (_gate)
        {
            if (_disposed || (_vrSystemFnTable == 0 && !TryAttach()) || _getPoses == null || _getRoleIndex == null)
            {
                return OpenVrPose.None;
            }

            long now = _time.GetTimestamp();
            fixed (TrackedDevicePose* posePtr = _poses)
            {
                _getPoses(TrackingUniverseStanding, 0.0f, posePtr, MaxTrackedDevices);
            }

            TrackedDevicePose hmd = _poses[0];
            if (hmd.DeviceIsConnected == 0 || hmd.PoseIsValid == 0)
            {
                if (_lastValidHmdAt != 0 && _time.GetElapsedTime(_lastValidHmdAt, now) > DisconnectTimeout)
                {
                    Detach();
                    _nextProbeAt = now + (long)(ProbeInterval.TotalSeconds * _time.TimestampFrequency);
                }

                return OpenVrPose.None;
            }

            _lastValidHmdAt = now;
            return BuildPose(in hmd, windowWidth, windowHeight);
        }
    }

    public bool TryOpenVrView()
    {
        lock (_gate)
        {
            if (_disposed || (_vrSystemFnTable == 0 && !TryAttach()))
            {
                return false;
            }

            nint settingsFnTable = TryQueryInterface(IvRSettingsFnTable003);
            if (settingsFnTable == 0)
            {
                return false;
            }

            nint* slots = (nint*)settingsFnTable;
            nint setBoolPtr = slots[SlotSettingsSetBool];
            nint getBoolPtr = slots[SlotSettingsGetBool];
            if (setBoolPtr == 0)
            {
                return false;
            }

            var setBool = (delegate* unmanaged[Stdcall]<byte*, byte*, byte, out int, void>)setBoolPtr;
            fixed (byte* section = "steamvr\0"u8)
            fixed (byte* key = "showMirrorView\0"u8)
            {
                if (getBoolPtr != 0)
                {
                    var getBool = (delegate* unmanaged[Stdcall]<byte*, byte*, out int, byte>)getBoolPtr;
                    byte current = getBool(section, key, out int getErr);
                    if (getErr == 0 && current != 0)
                    {
                        setBool(section, key, 0, out _);
                    }
                }

                setBool(section, key, 1, out int setErr);
                return setErr == 0;
            }
        }
    }

    public void Dispose()
    {
        lock (_gate)
        {
            if (_disposed)
            {
                return;
            }

            _disposed = true;
            Detach();
            if (_libraryHandle != 0)
            {
                NativeLibrary.Free(_libraryHandle);
                _libraryHandle = 0;
            }
        }
    }

    private OpenVrPose BuildPose(in TrackedDevicePose hmd, int windowWidth, int windowHeight)
    {
        float localOmegaX = (hmd.M00 * hmd.AngVelX) + (hmd.M10 * hmd.AngVelY) + (hmd.M20 * hmd.AngVelZ);
        float localOmegaY = (hmd.M01 * hmd.AngVelX) + (hmd.M11 * hmd.AngVelY) + (hmd.M21 * hmd.AngVelZ);
        float yawRight = float.IsFinite(localOmegaY) ? Math.Clamp(-localOmegaY, -12.0f, 12.0f) : 0.0f;
        float pitchUp = float.IsFinite(localOmegaX) ? Math.Clamp(localOmegaX, -10.0f, 10.0f) : 0.0f;

        float aspect = windowHeight > 0 ? Math.Clamp((float)windowWidth / windowHeight, 1.0f, 2.5f) : 16.0f / 9.0f;
        const float TanHalfFovY = 0.58f;
        float tanHalfFovX = TanHalfFovY * aspect;

        (bool leftValid, float lx, float ly, float ld) = ProjectController(TrackedControllerRoleLeftHand, in hmd, tanHalfFovX, TanHalfFovY);
        (bool rightValid, float rx, float ry, float rd) = ProjectController(TrackedControllerRoleRightHand, in hmd, tanHalfFovX, TanHalfFovY);

        return new OpenVrPose(
            HasHmd: true,
            yawRight,
            pitchUp,
            leftValid,
            lx,
            ly,
            ld,
            rightValid,
            rx,
            ry,
            rd);
    }

    private (bool Valid, float NormX, float NormY, float DepthM) ProjectController(
        int role,
        in TrackedDevicePose hmd,
        float tanHalfFovX,
        float tanHalfFovY)
    {
        uint deviceIndex = _getRoleIndex(role);
        if (deviceIndex is InvalidDeviceIndex or >= MaxTrackedDevices)
        {
            return default;
        }

        TrackedDevicePose pose = _poses[deviceIndex];
        if (pose.DeviceIsConnected == 0 || pose.PoseIsValid == 0)
        {
            return default;
        }

        float dx = pose.M03 - hmd.M03;
        float dy = pose.M13 - hmd.M13;
        float dz = pose.M23 - hmd.M23;

        float localX = (hmd.M00 * dx) + (hmd.M10 * dy) + (hmd.M20 * dz);
        float localY = (hmd.M01 * dx) + (hmd.M11 * dy) + (hmd.M21 * dz);
        float depth = -((hmd.M02 * dx) + (hmd.M12 * dy) + (hmd.M22 * dz));
        if (!float.IsFinite(depth) || depth is < 0.08f or > 2.5f)
        {
            return default;
        }

        float normX = localX / (depth * tanHalfFovX);
        float normY = localY / (depth * tanHalfFovY);
        return float.IsFinite(normX) && float.IsFinite(normY)
            ? (true, Math.Clamp(normX, -1.5f, 1.5f), Math.Clamp(normY, -1.5f, 1.5f), depth)
            : default;
    }

    private bool TryAttach()
    {
        long now = _time.GetTimestamp();
        if (now < _nextProbeAt)
        {
            return false;
        }

        _nextProbeAt = now + (long)(ProbeInterval.TotalSeconds * _time.TimestampFrequency);
        if (!IsVrServerRunning() || (_libraryHandle == 0 && !TryLoadOpenVrLibrary()))
        {
            return false;
        }

        nint fnTable = TryQueryInterface(IvRSystemFnTable022);
        if (fnTable == 0)
        {
            _ = _vrInitInternal(out int initErr, VrApplicationBackground);
            if (initErr != 0)
            {
                return false;
            }

            _ownsInit = true;
            fnTable = TryQueryInterface(IvRSystemFnTable022);
            if (fnTable == 0)
            {
                Detach();
                return false;
            }
        }

        nint* slots = (nint*)fnTable;
        nint posesPtr = slots[SlotGetDeviceToAbsoluteTrackingPose];
        nint rolePtr = slots[SlotGetTrackedDeviceIndexForControllerRole];
        if (posesPtr == 0 || rolePtr == 0)
        {
            Detach();
            return false;
        }

        _vrSystemFnTable = fnTable;
        _getPoses = (delegate* unmanaged[Stdcall]<int, float, TrackedDevicePose*, uint, void>)posesPtr;
        _getRoleIndex = (delegate* unmanaged[Stdcall]<int, uint>)rolePtr;
        _lastValidHmdAt = now;
        return true;
    }

    private nint TryQueryInterface(string interfaceName)
    {
        if (_vrGetGenericInterface == null)
        {
            return 0;
        }

        nint namePtr = Marshal.StringToHGlobalAnsi(interfaceName);
        try
        {
            nint table = _vrGetGenericInterface(namePtr, out int err);
            return err == 0 ? table : 0;
        }
        finally
        {
            Marshal.FreeHGlobal(namePtr);
        }
    }

    private bool TryLoadOpenVrLibrary()
    {
        string? dllPath = FindOpenVrDllPath();
        if (dllPath is null || !NativeLibrary.TryLoad(dllPath, out nint handle))
        {
            return false;
        }

        if (!NativeLibrary.TryGetExport(handle, "VR_InitInternal", out nint initPtr)
            || !NativeLibrary.TryGetExport(handle, "VR_ShutdownInternal", out nint shutdownPtr)
            || !NativeLibrary.TryGetExport(handle, "VR_GetGenericInterface", out nint ifacePtr))
        {
            NativeLibrary.Free(handle);
            return false;
        }

        _libraryHandle = handle;
        _vrInitInternal = (delegate* unmanaged[Cdecl]<out int, int, nint>)initPtr;
        _vrShutdownInternal = (delegate* unmanaged[Cdecl]<void>)shutdownPtr;
        _vrGetGenericInterface = (delegate* unmanaged[Cdecl]<nint, out int, nint>)ifacePtr;
        return true;
    }

    private void Detach()
    {
        _vrSystemFnTable = 0;
        _getPoses = null;
        _getRoleIndex = null;
        _lastValidHmdAt = 0;
        if (_ownsInit && _vrShutdownInternal != null)
        {
            _vrShutdownInternal();
            _ownsInit = false;
        }
    }

    private static bool IsVrServerRunning()
    {
        Process[] procs = Process.GetProcessesByName("vrserver");
        bool running = procs.Length > 0;
        for (int index = 0; index < procs.Length; index++)
        {
            procs[index].Dispose();
        }

        return running;
    }

    private static string? FindOpenVrDllPath()
    {
        string? fromConfig = TryFindOpenVrDllFromConfig();
        if (fromConfig is not null)
        {
            return fromConfig;
        }

        const string DefaultSteamVrDll = @"C:\Program Files (x86)\Steam\steamapps\common\SteamVR\bin\win64\openvr_api.dll";
        return File.Exists(DefaultSteamVrDll) ? DefaultSteamVrDll : null;
    }

    private static string? TryFindOpenVrDllFromConfig()
    {
        string localAppData = Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData);
        if (string.IsNullOrEmpty(localAppData))
        {
            return null;
        }

        string vrPathFile = Path.Combine(localAppData, "openvr", "openvrpaths.vrpath");
        if (!File.Exists(vrPathFile))
        {
            return null;
        }

        try
        {
            using FileStream stream = File.OpenRead(vrPathFile);
            using var doc = JsonDocument.Parse(stream);
            if (!doc.RootElement.TryGetProperty("runtime", out JsonElement runtimes)
                || runtimes.ValueKind != JsonValueKind.Array)
            {
                return null;
            }

            foreach (JsonElement item in runtimes.EnumerateArray())
            {
                string? dir = item.GetString();
                if (string.IsNullOrWhiteSpace(dir))
                {
                    continue;
                }

                string candidate = Path.Combine(dir, "bin", "win64", "openvr_api.dll");
                if (File.Exists(candidate))
                {
                    return candidate;
                }
            }

            return null;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or JsonException)
        {
            return null;
        }
    }

    [StructLayout(LayoutKind.Sequential, Pack = 4)]
    private struct TrackedDevicePose
    {
        public float M00;
        public float M01;
        public float M02;
        public float M03;
        public float M10;
        public float M11;
        public float M12;
        public float M13;
        public float M20;
        public float M21;
        public float M22;
        public float M23;
        public float VelX;
        public float VelY;
        public float VelZ;
        public float AngVelX;
        public float AngVelY;
        public float AngVelZ;
        public int TrackingResult;
        public byte PoseIsValid;
        public byte DeviceIsConnected;
    }
}
