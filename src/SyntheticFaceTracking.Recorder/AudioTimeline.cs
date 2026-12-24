namespace SyntheticFaceTracking.Recorder;

internal sealed class AudioTimeline
{
    public static readonly TimeSpan GapThreshold = TimeSpan.FromMilliseconds(100);

    private readonly long _frequency;
    private readonly long _thresholdSamples;

    public AudioTimeline(long frequency)
    {
        _frequency = frequency;
        _thresholdSamples = (long)(GapThreshold.TotalSeconds * AudioFormat.SampleRate);
    }

    public long StartTicks { get; private set; }

    public long Samples { get; private set; }

    public int GapCount { get; private set; }

    public long GapSamples { get; private set; }

    public bool HasStarted => Samples > 0;

    public long Advance(int sampleCount, long lastSampleTicks)
    {
        if (!HasStarted)
        {
            StartTicks = lastSampleTicks - (sampleCount * _frequency / AudioFormat.SampleRate);
            Samples = sampleCount;
            return 0;
        }

        long expected = (long)Math.Round((lastSampleTicks - StartTicks) * (double)AudioFormat.SampleRate / _frequency);
        long deficit = expected - (Samples + sampleCount);
        long gap = deficit > _thresholdSamples ? deficit : 0;
        if (gap > 0)
        {
            GapCount++;
            GapSamples += gap;
        }

        Samples += gap + sampleCount;
        return gap;
    }
}
