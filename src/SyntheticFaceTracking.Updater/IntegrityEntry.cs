namespace SyntheticFaceTracking.Updater;

internal readonly record struct IntegrityEntry(string Sha256, long Size, string RelativePath);
