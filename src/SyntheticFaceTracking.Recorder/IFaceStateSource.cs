namespace SyntheticFaceTracking.Recorder;

internal interface IFaceStateSource : IDisposable
{
    bool TryRead(Span<byte> destination);

    void Reset();
}
