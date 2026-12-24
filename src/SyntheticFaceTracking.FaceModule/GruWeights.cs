namespace SyntheticFaceTracking.FaceModule;

internal sealed record GruWeights(Matrix Input, Matrix Memory, float[] InputBias, float[] MemoryBias);
