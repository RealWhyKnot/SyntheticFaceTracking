using System.Runtime.CompilerServices;
using System.Runtime.InteropServices;

namespace SyntheticFaceTracking.FaceModule.Eye;

internal sealed unsafe class NativeVrViewTaskDialog : IVrViewPrompt
{
    private const int IdOpenSteamVrView = 101;
    private const int IdKeepUsingVrChat = 102;
    private const uint DialogWidth = 240;

    private const string WindowTitle = "Synthetic Face Tracking";
    private const string MainInstruction = "Open SteamVR VR View or turn on VRChat Steadycam";
    private const string Content = "Eye tracking is using the VRChat window because SteamVR's VR View isn't open. Without VRChat Steadycam or SteamVR VR View, eye tracking is much worse in VR.";
    private const string OpenVrViewLabel = "Open SteamVR VR View";
    private const string KeepVrChatLabel = "Keep using VRChat";
    private const string DontShowAgainLabel = "Don't show this again";

    public VrViewPromptResult Show(CancellationToken cancellationToken)
    {
        if (cancellationToken.IsCancellationRequested)
        {
            return new VrViewPromptResult(VrViewPromptAction.Dismissed, DontShowAgain: false);
        }

        if (!VrViewTaskDialogNative.TryAcquireComCtl32V6(
                out nint actCtx,
                out nuint cookie,
                out nint comctl,
                out delegate* unmanaged[Stdcall]<VrViewTaskDialogNative.InitCommonControlsExInfo*, int> initCommonControlsEx,
                out delegate* unmanaged[Stdcall]<VrViewTaskDialogNative.TaskDialogConfig*, out int, out int, out int, int> taskDialogIndirect))
        {
            return new VrViewPromptResult(VrViewPromptAction.Dismissed, DontShowAgain: false);
        }

        try
        {
            var controls = new VrViewTaskDialogNative.InitCommonControlsExInfo
            {
                Size = (uint)sizeof(VrViewTaskDialogNative.InitCommonControlsExInfo),
                Controls = VrViewTaskDialogNative.IccStandardClasses,
            };
            _ = initCommonControlsEx(&controls);

            var dialogState = new ActiveDialogState(cancellationToken);
            var stateHandle = GCHandle.Alloc(dialogState);
            using CancellationTokenRegistration cancelRegistration = cancellationToken.Register(dialogState.RequestClose);
            try
            {
                return InvokeDialog(taskDialogIndirect, GCHandle.ToIntPtr(stateHandle), cancellationToken);
            }
            finally
            {
                stateHandle.Free();
            }
        }
        finally
        {
            VrViewTaskDialogNative.ReleaseComCtl32V6(actCtx, cookie, comctl);
        }
    }

    private static VrViewPromptResult InvokeDialog(
        delegate* unmanaged[Stdcall]<VrViewTaskDialogNative.TaskDialogConfig*, out int, out int, out int, int> taskDialogIndirect,
        nint callbackData,
        CancellationToken cancellationToken)
    {
        fixed (char* titlePtr = WindowTitle)
        fixed (char* instructionPtr = MainInstruction)
        fixed (char* contentPtr = Content)
        fixed (char* openLabelPtr = OpenVrViewLabel)
        fixed (char* keepLabelPtr = KeepVrChatLabel)
        fixed (char* verifyPtr = DontShowAgainLabel)
        {
            VrViewTaskDialogNative.TaskDialogButton* buttons = stackalloc VrViewTaskDialogNative.TaskDialogButton[2];
            buttons[0] = new VrViewTaskDialogNative.TaskDialogButton
            {
                ButtonId = IdOpenSteamVrView,
                Text = (nint)openLabelPtr,
            };
            buttons[1] = new VrViewTaskDialogNative.TaskDialogButton
            {
                ButtonId = IdKeepUsingVrChat,
                Text = (nint)keepLabelPtr,
            };

            var config = new VrViewTaskDialogNative.TaskDialogConfig
            {
                Size = (uint)sizeof(VrViewTaskDialogNative.TaskDialogConfig),
                Flags = VrViewTaskDialogNative.TdfAllowDialogCancellation | VrViewTaskDialogNative.TdfSizeToContent,
                WindowTitle = (nint)titlePtr,
                MainIcon = VrViewTaskDialogNative.TdWarningIcon,
                MainInstruction = (nint)instructionPtr,
                Content = (nint)contentPtr,
                ButtonCount = 2,
                Buttons = (nint)buttons,
                DefaultButton = IdOpenSteamVrView,
                VerificationText = (nint)verifyPtr,
                Callback = &OnDialogCallback,
                CallbackData = callbackData,
                Width = DialogWidth,
            };

            int hr = taskDialogIndirect(&config, out int button, out _, out int verificationChecked);
            if (hr < 0 || cancellationToken.IsCancellationRequested)
            {
                return new VrViewPromptResult(VrViewPromptAction.Dismissed, DontShowAgain: false);
            }

            VrViewPromptAction action = button switch
            {
                IdOpenSteamVrView => VrViewPromptAction.OpenSteamVrView,
                IdKeepUsingVrChat => VrViewPromptAction.KeepUsingVrChat,
                _ => VrViewPromptAction.Dismissed,
            };
            return new VrViewPromptResult(action, verificationChecked != 0);
        }
    }

    [UnmanagedCallersOnly(CallConvs = [typeof(CallConvStdcall)])]
    private static int OnDialogCallback(
        nint windowHandle,
        uint notification,
        nuint wParam,
        nint lParam,
        nint refData)
    {
        _ = wParam;
        _ = lParam;
        if (refData == 0 || GCHandle.FromIntPtr(refData).Target is not ActiveDialogState state)
        {
            return 0;
        }

        if (notification == VrViewTaskDialogNative.TdnCreated)
        {
            state.Attach(windowHandle);
        }
        else if (notification == VrViewTaskDialogNative.TdnDestroyed)
        {
            state.Detach();
        }

        return 0;
    }

    private sealed class ActiveDialogState
    {
        private readonly Lock _gate = new();
        private readonly CancellationToken _cancellationToken;
        private nint _windowHandle;
        private bool _closeRequested;

        public ActiveDialogState(CancellationToken cancellationToken)
        {
            _cancellationToken = cancellationToken;
        }

        public void Attach(nint windowHandle)
        {
            bool closeNow;
            lock (_gate)
            {
                _windowHandle = windowHandle;
                closeNow = _closeRequested || _cancellationToken.IsCancellationRequested;
            }

            if (closeNow && windowHandle != 0)
            {
                _ = VrViewTaskDialogNative.PostMessage(
                    windowHandle,
                    VrViewTaskDialogNative.TdmClickButton,
                    VrViewTaskDialogNative.IdCancel,
                    0);
            }
        }

        public void Detach()
        {
            lock (_gate)
            {
                _windowHandle = 0;
            }
        }

        public void RequestClose()
        {
            nint hwnd;
            lock (_gate)
            {
                _closeRequested = true;
                hwnd = _windowHandle;
            }

            if (hwnd != 0)
            {
                _ = VrViewTaskDialogNative.PostMessage(
                    hwnd,
                    VrViewTaskDialogNative.TdmClickButton,
                    VrViewTaskDialogNative.IdCancel,
                    0);
            }
        }
    }
}
