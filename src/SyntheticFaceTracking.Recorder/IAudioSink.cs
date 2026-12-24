namespace SyntheticFaceTracking.Recorder;

internal interface IAudioSink
{
    void WriteAudio(ReadOnlySpan<float> samples, long lastSampleTimestamp);
}
