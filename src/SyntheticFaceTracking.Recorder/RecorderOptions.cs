namespace SyntheticFaceTracking.Recorder;

internal sealed record RecorderOptions
{
    public required string DataDirectory { get; init; }

    public string? DeviceFilter { get; init; }

    public TimeSpan IdleTimeout { get; init; } = TimeSpan.FromSeconds(30);

    public int PollHz { get; init; } = 120;

    public double MinSessionSeconds { get; init; } = 5.0;

    public TimeSpan WaitPollInterval { get; init; } = TimeSpan.FromSeconds(1);

    public TimeSpan KeepaliveInterval { get; init; } = TimeSpan.FromSeconds(1);

    public TimeSpan CheckpointInterval { get; init; } = TimeSpan.FromSeconds(5);

    public TimeSpan StatusInterval { get; init; } = TimeSpan.FromMinutes(1);

    public TimeSpan PollInterval => TimeSpan.FromSeconds(1.0 / PollHz);
}
