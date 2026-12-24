using System.IO.MemoryMappedFiles;

namespace SyntheticFaceTracking.Recorder;

internal sealed unsafe class SharedMemoryFaceSource : IFaceStateSource
{
    public const string MapName = "VirtualDesktop.BodyState";

    public const int MaxReadAttempts = 5;

    private readonly string _mapName;
    private MemoryMappedFile? _file;
    private MemoryMappedViewAccessor? _view;
    private byte* _pointer;

    public SharedMemoryFaceSource()
        : this(MapName)
    {
    }

    public SharedMemoryFaceSource(string mapName)
    {
        _mapName = mapName;
    }

    public bool IsConnected => _pointer != null;

    public bool TryRead(Span<byte> destination)
    {
        if (destination.Length < VdFaceState.Size)
        {
            throw new ArgumentException($"destination needs {VdFaceState.Size} bytes", nameof(destination));
        }

        if (_pointer == null && !TryConnect())
        {
            return false;
        }

        var shared = new ReadOnlySpan<byte>(_pointer, VdFaceState.Size);
        Span<byte> check = stackalloc byte[VdFaceState.Size];
        shared.CopyTo(destination);
        for (int attempt = 0; attempt < MaxReadAttempts; attempt++)
        {
            Thread.MemoryBarrier();
            shared.CopyTo(check);
            if (check.SequenceEqual(destination[..VdFaceState.Size]))
            {
                return true;
            }

            check.CopyTo(destination);
        }

        return false;
    }

    public void Reset() => Disconnect();

    public void Dispose() => Disconnect();

    private bool TryConnect()
    {
        try
        {
            _file = MemoryMappedFile.OpenExisting(_mapName, MemoryMappedFileRights.Read);
            _view = _file.CreateViewAccessor(0, VdFaceState.Size, MemoryMappedFileAccess.Read);
            if (_view.Capacity < VdFaceState.Size)
            {
                Disconnect();
                return false;
            }

            byte* pointer = null;
            _view.SafeMemoryMappedViewHandle.AcquirePointer(ref pointer);
            if (pointer == null)
            {
                Disconnect();
                return false;
            }

            _pointer = pointer + _view.PointerOffset;
            return true;
        }
        catch (Exception ex) when (ex is IOException or UnauthorizedAccessException or ArgumentOutOfRangeException or NotSupportedException)
        {
            Disconnect();
            return false;
        }
    }

    private void Disconnect()
    {
        if (_pointer != null && _view is not null)
        {
            _view.SafeMemoryMappedViewHandle.ReleasePointer();
        }

        _pointer = null;
        _view?.Dispose();
        _view = null;
        _file?.Dispose();
        _file = null;
    }
}
