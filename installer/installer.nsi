Unicode true

!ifndef VERSION | VIVERSION | CHANNEL | MODULEID | APP_PAYLOAD | MODULE_PAYLOAD | MODULE_FILELIST | OUTFILE | LICENSEFILE
	!error "Build with installer\build.ps1"
!endif

!define APPNAME "Synthetic Face Tracking"
!define UPDATER_EXE "SyntheticFaceTracking.Updater.exe"
!define UNINSTALLER "Uninstall.exe"
!define PUBLISHER "WhyKnot"
!define ARPKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\SyntheticFaceTracking"
!define VRCFT_ARPKEY "Software\Microsoft\Windows\CurrentVersion\Uninstall\VRCFaceTracking"
!define SHORTCUT_NAME "Update Synthetic Face Tracking.lnk"
!define SETTINGSDIR "$APPDATA\VRCFaceTracking\SyntheticFaceTracking"
!define LOCALDIR "$LOCALAPPDATA\SyntheticFaceTracking"
!define VRCFT_URL "https://github.com/RealWhyKnot/VRCFaceTracking/releases/latest"

Name "${APPNAME}"
OutFile "${OUTFILE}"
InstallDir "$LOCALAPPDATA\Programs\SyntheticFaceTracking"
InstallDirRegKey HKCU "${ARPKEY}" "InstallLocation"
RequestExecutionLevel user
SetCompressor /SOLID lzma
ManifestDPIAware true
CRCCheck force
BrandingText "${APPNAME} ${VERSION}"

!include "MUI2.nsh"
!include "nsDialogs.nsh"
!include "FileFunc.nsh"
!include "LogicLib.nsh"

!ifdef ICON
	!define MUI_ICON "${ICON}"
	!define MUI_UNICON "${ICON}"
!endif
!define MUI_ABORTWARNING

Var UpdateMode
Var WaitPid
Var ModuleDir
Var VrcftExe
Var Upgrade
Var Purge
Var PurgeBox

!define MUI_WELCOMEPAGE_TITLE "Install ${APPNAME} ${VERSION}"
!define MUI_WELCOMEPAGE_TEXT "Setup installs the Synthetic Face Tracking module for VRCFaceTracking and adds an updater shortcut to your Start menu.$\r$\n$\r$\nExisting settings in %APPDATA%\VRCFaceTracking\SyntheticFaceTracking stay in place.$\r$\n$\r$\nSelect Next to continue."
!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipOnUpdate
!insertmacro MUI_PAGE_WELCOME

!define MUI_PAGE_CUSTOMFUNCTION_PRE SkipOnUpdate
!insertmacro MUI_PAGE_LICENSE "${LICENSEFILE}"

!insertmacro MUI_PAGE_INSTFILES

!define MUI_FINISHPAGE_TITLE "${APPNAME} ${VERSION} installed"
!define MUI_FINISHPAGE_TEXT "The module is installed for VRCFaceTracking. To check for updates later, open Update Synthetic Face Tracking from your Start menu."
!define MUI_FINISHPAGE_RUN
!define MUI_FINISHPAGE_RUN_TEXT "Start VRCFaceTracking"
!define MUI_FINISHPAGE_RUN_FUNCTION LaunchVrcft
!define MUI_FINISHPAGE_LINK "Need VRCFaceTracking? Download it on GitHub"
!define MUI_FINISHPAGE_LINK_LOCATION "${VRCFT_URL}"
!define MUI_PAGE_CUSTOMFUNCTION_SHOW ConfigureFinishPage
!insertmacro MUI_PAGE_FINISH

!insertmacro MUI_UNPAGE_CONFIRM
UninstPage custom un.OptionsPage un.OptionsLeave
!insertmacro MUI_UNPAGE_INSTFILES
!insertmacro MUI_LANGUAGE "English"

VIProductVersion "${VIVERSION}"
VIAddVersionKey "ProductName" "${APPNAME}"
VIAddVersionKey "CompanyName" "${PUBLISHER}"
VIAddVersionKey "FileVersion" "${VERSION}"
VIAddVersionKey "ProductVersion" "${VERSION}"
VIAddVersionKey "FileDescription" "${APPNAME} Setup"
VIAddVersionKey "LegalCopyright" "Copyright (c) 2026 ${PUBLISHER}"

!macro IsRunning EXE
	nsExec::ExecToStack 'cmd /c tasklist /NH /FI "IMAGENAME eq ${EXE}" | find /I "${EXE}"'
	Pop $0
	Pop $3
!macroend

!macro DetectVrcft VAR
	StrCpy ${VAR} ""
	ReadRegStr $0 HKCU "${VRCFT_ARPKEY}" "InstallLocation"
	${If} $0 != ""
	${AndIf} ${FileExists} "$0\VRCFaceTracking.exe"
		StrCpy ${VAR} "$0\VRCFaceTracking.exe"
	${EndIf}
	${If} ${VAR} == ""
	${AndIf} ${FileExists} "$LOCALAPPDATA\Programs\VRCFaceTracking\VRCFaceTracking.exe"
		StrCpy ${VAR} "$LOCALAPPDATA\Programs\VRCFaceTracking\VRCFaceTracking.exe"
	${EndIf}
	${If} ${VAR} == ""
		ReadRegStr $0 HKCU "Software\Valve\Steam" "SteamPath"
		${If} $0 != ""
		${AndIf} ${FileExists} "$0\steamapps\common\VRCFaceTracking\VRCFaceTracking.exe"
			StrCpy ${VAR} "$0\steamapps\common\VRCFaceTracking\VRCFaceTracking.exe"
		${EndIf}
	${EndIf}
!macroend

!macro CaptureRunningVrcft VAR
	nsExec::ExecToStack `powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -Command "$$p = Get-Process -Name VRCFaceTracking -ErrorAction SilentlyContinue | Select-Object -First 1; if ($$p -and $$p.Path) { [Console]::Out.Write($$p.Path) }"`
	Pop $0
	Pop $1
	${If} $0 == 0
	${AndIf} $1 != ""
		${Do}
			StrLen $3 $1
			${If} $3 == 0
				${Break}
			${EndIf}
			StrCpy $2 $1 1 -1
			${If} $2 == "$\n"
			${OrIf} $2 == "$\r"
				StrCpy $1 $1 -1
			${Else}
				${Break}
			${EndIf}
		${Loop}
		${If} $1 != ""
		${AndIf} ${FileExists} "$1"
			StrCpy ${VAR} "$1"
		${EndIf}
	${EndIf}
!macroend

!macro CloseVrcftGracefully
	nsExec::Exec `powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -Command "$$procs = @(Get-Process -Name VRCFaceTracking -ErrorAction SilentlyContinue); foreach ($$p in $$procs) { try { $$null = $$p.CloseMainWindow() } catch {} }; $$until = (Get-Date).AddSeconds(15); while (Get-Process -Name VRCFaceTracking, VRCFaceTracking.ModuleProcess -ErrorAction SilentlyContinue) { if ((Get-Date) -gt $$until) { exit 1 }; Start-Sleep -Milliseconds 200 }; exit 0"`
	Pop $0
!macroend

!macro GuardHostRunning CAPTURE_PATH
	${Do}
		StrCpy $1 ""
		!insertmacro IsRunning "VRCFaceTracking.exe"
		${If} $0 = 0
			StrCpy $1 "VRCFaceTracking is running and needs to close before continuing."
		${Else}
			!insertmacro IsRunning "VRCFaceTracking.ModuleProcess.exe"
			${If} $0 = 0
				StrCpy $1 "A VRCFaceTracking module process is still closing."
			${EndIf}
		${EndIf}
		${If} $1 == ""
			${Break}
		${EndIf}
		${If} ${Silent}
			SetErrorLevel 5
			Quit
		${EndIf}
		MessageBox MB_YESNOCANCEL|MB_ICONEXCLAMATION "$1$\r$\n$\r$\nSelect Yes to close VRCFaceTracking now, No to check again after closing it yourself, or Cancel to stop." IDYES close_host IDNO retry_host
		Quit
		close_host:
		!if "${CAPTURE_PATH}" == "1"
			${If} $VrcftExe == ""
				!insertmacro CaptureRunningVrcft $VrcftExe
			${EndIf}
		!endif
		!insertmacro CloseVrcftGracefully
		retry_host:
	${Loop}
!macroend

Function .onInit
	StrCpy $UpdateMode 0
	StrCpy $WaitPid ""
	StrCpy $ModuleDir "$APPDATA\VRCFaceTracking\CustomLibs\${MODULEID}"
	StrCpy $VrcftExe ""

	${GetParameters} $R0

	ClearErrors
	${GetOptions} $R0 "/UPDATE" $R1
	${IfNot} ${Errors}
		StrCpy $UpdateMode 1
	${EndIf}

	ClearErrors
	${GetOptions} $R0 "/WAITPID=" $R1
	${IfNot} ${Errors}
		StrCpy $WaitPid "$R1"
	${EndIf}

	ClearErrors
	${GetOptions} $R0 "/MODULEDIR=" $R1
	${IfNot} ${Errors}
		${If} $R1 != ""
			StrCpy $ModuleDir "$R1"
		${EndIf}
	${EndIf}

	ClearErrors
	${GetOptions} $R0 "/RELAUNCHVRCFT=" $R1
	${IfNot} ${Errors}
		${If} $R1 != ""
		${AndIf} ${FileExists} "$R1"
			StrCpy $VrcftExe "$R1"
		${EndIf}
	${EndIf}

	!insertmacro GuardHostRunning 1

	${If} $VrcftExe == ""
		!insertmacro DetectVrcft $VrcftExe
	${EndIf}
FunctionEnd

Function SkipOnUpdate
	${If} $UpdateMode == 1
		Abort
	${EndIf}
FunctionEnd

Function ConfigureFinishPage
	${If} $VrcftExe == ""
		SendMessage $mui.FinishPage.Run ${BM_SETCHECK} ${BST_UNCHECKED} 0
		ShowWindow $mui.FinishPage.Run ${SW_HIDE}
		ShowWindow $mui.FinishPage.Link ${SW_SHOW}
	${Else}
		ShowWindow $mui.FinishPage.Run ${SW_SHOW}
		ShowWindow $mui.FinishPage.Link ${SW_HIDE}
	${EndIf}
FunctionEnd

Function LaunchVrcft
	${If} $VrcftExe != ""
	${AndIf} ${FileExists} "$VrcftExe"
		ExecShell "open" "$VrcftExe"
	${EndIf}
FunctionEnd

Function un.onInit
	StrCpy $Upgrade 0
	StrCpy $Purge 0
	StrCpy $ModuleDir "$APPDATA\VRCFaceTracking\CustomLibs\${MODULEID}"

	ReadRegStr $0 HKCU "${ARPKEY}" "ModuleDir"
	${If} $0 != ""
		StrCpy $ModuleDir "$0"
	${EndIf}

	${GetParameters} $R0
	ClearErrors
	${GetOptions} $R0 "/UPGRADE" $R1
	${IfNot} ${Errors}
		StrCpy $Upgrade 1
	${EndIf}

	ClearErrors
	${GetOptions} $R0 "/PURGE" $R1
	${IfNot} ${Errors}
		StrCpy $Purge 1
	${EndIf}

	!insertmacro GuardHostRunning 0
FunctionEnd

Function un.OptionsPage
	!insertmacro MUI_HEADER_TEXT "Your settings" "Choose whether to keep your Synthetic Face Tracking settings."
	nsDialogs::Create 1018
	Pop $0
	${NSD_CreateCheckbox} 0 0 100% 12u "Also delete my settings and custom model"
	Pop $PurgeBox
	${If} $Purge == 1
		${NSD_Check} $PurgeBox
	${EndIf}
	${NSD_CreateLabel} 0 20u 100% 30u "Leave this unchecked to keep ${SETTINGSDIR} for future installs."
	Pop $0
	nsDialogs::Show
FunctionEnd

Function un.OptionsLeave
	${NSD_GetState} $PurgeBox $Purge
	${If} $Purge != 1
		StrCpy $Purge 0
	${EndIf}
FunctionEnd

Section "Install"
	${If} $WaitPid != ""
		DetailPrint "Waiting for the updater to close..."
		System::Call 'kernel32::SetEnvironmentVariable(t "SFT_WAIT_PID", t "$WaitPid")'
		nsExec::Exec `powershell.exe -NoProfile -NonInteractive -WindowStyle Hidden -Command "$$waitId = 0; if ([int]::TryParse($$env:SFT_WAIT_PID, [ref]$$waitId) -and $$waitId -gt 0) { Wait-Process -Id $$waitId -Timeout 15 -ErrorAction SilentlyContinue }"`
		Pop $0
	${EndIf}

	ReadRegStr $0 HKCU "${ARPKEY}" "InstallLocation"
	${If} $0 != ""
	${AndIf} ${FileExists} "$0\${UNINSTALLER}"
		DetailPrint "Removing the previous installation from $0"
		ExecWait '"$0\${UNINSTALLER}" /S /UPGRADE _?=$0' $1
		${If} $1 != 0
			DetailPrint "The previous uninstaller returned $1"
		${EndIf}
		${If} $0 != $INSTDIR
			Delete "$0\${UNINSTALLER}"
			RMDir "$0"
		${EndIf}
	${EndIf}

	DetailPrint "Installing module files to $ModuleDir"
	CreateDirectory "$ModuleDir"
	SetOutPath "$ModuleDir"
	File /r "${MODULE_PAYLOAD}\*"

	DetailPrint "Installing updater to $INSTDIR"
	CreateDirectory "$INSTDIR"
	SetOutPath "$INSTDIR"
	Delete "$INSTDIR\${UPDATER_EXE}.old"
	ClearErrors
	Delete "$INSTDIR\${UPDATER_EXE}"
	${If} ${Errors}
		Rename "$INSTDIR\${UPDATER_EXE}" "$INSTDIR\${UPDATER_EXE}.old"
		Delete /REBOOTOK "$INSTDIR\${UPDATER_EXE}.old"
	${EndIf}
	File "${APP_PAYLOAD}\${UPDATER_EXE}"
	File "/oname=LICENSE.txt" "${LICENSEFILE}"
	WriteUninstaller "$INSTDIR\${UNINSTALLER}"

	DetailPrint "Writing installation metadata"
	nsExec::ExecToLog /TIMEOUT=15000 '"$INSTDIR\${UPDATER_EXE}" --write-metadata --version-tag "${VERSION}" --channel "${CHANNEL}" --module-dir "$ModuleDir" --install-dir "$INSTDIR"'
	Pop $0
	${If} $0 != 0
		DetailPrint "Could not write install metadata ($0)"
	${EndIf}

	CreateShortcut "$SMPROGRAMS\${SHORTCUT_NAME}" "$INSTDIR\${UPDATER_EXE}" "" "$INSTDIR\${UPDATER_EXE}" 0

	WriteRegStr HKCU "${ARPKEY}" "DisplayName" "${APPNAME}"
	WriteRegStr HKCU "${ARPKEY}" "DisplayVersion" "${VERSION}"
	WriteRegStr HKCU "${ARPKEY}" "DisplayIcon" "$INSTDIR\${UPDATER_EXE},0"
	WriteRegStr HKCU "${ARPKEY}" "Publisher" "${PUBLISHER}"
	WriteRegStr HKCU "${ARPKEY}" "URLInfoAbout" "https://github.com/RealWhyKnot/SyntheticFaceTracking"
	WriteRegStr HKCU "${ARPKEY}" "InstallLocation" "$INSTDIR"
	WriteRegStr HKCU "${ARPKEY}" "ModuleDir" "$ModuleDir"
	WriteRegStr HKCU "${ARPKEY}" "UninstallString" '"$INSTDIR\${UNINSTALLER}"'
	WriteRegStr HKCU "${ARPKEY}" "QuietUninstallString" '"$INSTDIR\${UNINSTALLER}" /S'
	WriteRegDWORD HKCU "${ARPKEY}" "NoModify" 1
	WriteRegDWORD HKCU "${ARPKEY}" "NoRepair" 1

	${GetSize} "$INSTDIR" "/S=0K" $0 $1 $2
	${GetSize} "$ModuleDir" "/S=0K" $3 $4 $5
	IntOp $0 $0 + $3
	WriteRegDWORD HKCU "${ARPKEY}" "EstimatedSize" $0
SectionEnd

Section "Uninstall"
	!include /CHARSET=UTF8 "${MODULE_FILELIST}"

	${If} $Upgrade != 1
		RMDir "$ModuleDir"
		Delete "$SMPROGRAMS\${SHORTCUT_NAME}"
		DeleteRegKey HKCU "${ARPKEY}"
		RMDir /r "${LOCALDIR}\update"
		RMDir "${LOCALDIR}"
	${EndIf}

	Delete "$INSTDIR\${UPDATER_EXE}"
	Delete "$INSTDIR\${UPDATER_EXE}.old"
	Delete "$INSTDIR\install.json"
	Delete "$INSTDIR\LICENSE.txt"
	${If} $Upgrade != 1
		Delete "$INSTDIR\${UNINSTALLER}"
		RMDir "$INSTDIR"
	${EndIf}

	${If} $Upgrade != 1
	${AndIf} $Purge == 1
		RMDir /r "${SETTINGSDIR}"
		RMDir /r "${LOCALDIR}"
	${EndIf}
SectionEnd
