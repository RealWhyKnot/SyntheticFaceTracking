namespace SyntheticFaceTracking.Recorder;

internal interface IAudioSource : IDisposable
{
    string Start(IAudioSink sink);

    void Stop();

    bool IsAvailable();

    string? TakeFault();
}
