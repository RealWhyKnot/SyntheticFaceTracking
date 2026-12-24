namespace SyntheticFaceTracking.Recorder;

internal sealed class AudioLevelStats
{
    public const int BlockSamples = AudioFormat.SampleRate / 50;
    public const double SpeechThresholdDbfs = -42.0;
    public const double FloorDbfs = -100.0;
    private const double RecentSmoothing = 0.1;

    private double _blockSumSquares;
    private int _blockFill;
    private double _dbfsSum;

    public long Blocks { get; private set; }

    public long SpeechBlocks { get; private set; }

    public double RecentDbfs { get; private set; } = FloorDbfs;

    public double SpeechActiveRatio => Blocks == 0 ? 0.0 : SpeechBlocks / (double)Blocks;

    public double MeanDbfs => Blocks == 0 ? FloorDbfs : _dbfsSum / Blocks;

    public static double ToDbfs(double meanSquare) =>
        meanSquare <= 0.0 ? FloorDbfs : Math.Max(FloorDbfs, 10.0 * Math.Log10(meanSquare));

    public void Add(ReadOnlySpan<float> samples)
    {
        foreach (float sample in samples)
        {
            double clean = float.IsFinite(sample) ? sample : 0.0;
            _blockSumSquares += clean * clean;
            _blockFill++;
            if (_blockFill == BlockSamples)
            {
                CloseBlock();
            }
        }
    }

    private void CloseBlock()
    {
        double dbfs = ToDbfs(_blockSumSquares / BlockSamples);
        Blocks++;
        _dbfsSum += dbfs;
        if (dbfs > SpeechThresholdDbfs)
        {
            SpeechBlocks++;
        }

        RecentDbfs = Blocks == 1 ? dbfs : RecentDbfs + (RecentSmoothing * (dbfs - RecentDbfs));
        _blockSumSquares = 0.0;
        _blockFill = 0;
    }
}
