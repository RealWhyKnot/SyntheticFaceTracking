namespace SyntheticFaceTracking.FaceModule.Eye;

internal interface IVrViewPrompt
{
    VrViewPromptResult Show(CancellationToken cancellationToken);
}
