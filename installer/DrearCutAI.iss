; DrearCut AI by Mr Drear — Inno Setup 6 script
; Build the app first: scripts\build_windows.ps1 -SkipInstaller
; Then: scripts\build_installer.ps1

#define MyAppName "DrearCut AI"
#define MyAppVersion "1.4.0"
#define MyAppPublisher "Mr Drear"
#define MyAppExeName "DrearCutAI.exe"
#define MyAppURL "https://mrdrear.local"

[Setup]
AppId={{7D3B2A4E-9A51-4C0F-9E6D-3B7A1F2C8D90}
AppName={#MyAppName} by Mr Drear
AppVersion={#MyAppVersion}
AppVerName={#MyAppName} by Mr Drear {#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppPublisherURL={#MyAppURL}
DefaultDirName={localappdata}\Programs\DrearCut AI
DefaultGroupName=DrearCut AI
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\dist\installer
OutputBaseFilename=DrearCutAI-Setup-{#MyAppVersion}
SetupIconFile=..\drearcut\resources\app.ico
UninstallDisplayIcon={app}\{#MyAppExeName}
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
CloseApplications=yes
RestartApplications=no
InfoBeforeFile=INSTALL_NOTES.txt
MinVersion=10.0
DisableDirPage=no

[Languages]
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "Создать ярлык на рабочем столе"; GroupDescription: "Ярлыки:"; Flags: unchecked

[Files]
Source: "..\dist\DrearCutAI\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\DrearCut AI"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"
Name: "{group}\Удалить DrearCut AI"; Filename: "{uninstallexe}"
Name: "{autodesktop}\DrearCut AI"; Filename: "{app}\{#MyAppExeName}"; WorkingDir: "{app}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "Запустить DrearCut AI"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
; Кэш и временные файлы приложения. Модели и компоненты в
; %LOCALAPPDATA%\DrearCutAI намеренно сохраняются, чтобы не скачивать их снова.
Type: filesandordirs; Name: "{app}\_internal\__pycache__"
