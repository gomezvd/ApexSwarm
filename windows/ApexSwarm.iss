; Inno Setup script to build ApexSwarm-Windows-Setup.exe (optional CI / Windows build)
[Setup]
AppName=ApexSwarm Control
AppVersion=0.1.4
AppPublisher=ApexSwarm
DefaultDirName={localappdata}\ApexSwarm\bundle
DefaultGroupName=ApexSwarm Control
OutputDir=..\output\apps
OutputBaseFilename=ApexSwarm-Windows-Setup
SetupIconFile=ApexSwarmControl.ico
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "..\inkling_lab\apex_server.py"; DestDir: "{app}\inkling_lab"; Flags: ignoreversion
Source: "..\inkling_lab\web_ui.html"; DestDir: "{app}\inkling_lab"; Flags: ignoreversion
Source: "..\scripts\apex_swarm.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\apex_sandbox.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\apex_review.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\apex_utils.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\apex_verify_guards.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\apex_brute_fuzzer.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\scripts\swarm_code_utils.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "*"; DestDir: "{app}\windows"; Flags: ignoreversion recursesubdirs

[Icons]
Name: "{group}\Instalar y Configurar ApexSwarm"; Filename: "{app}\windows\Instalar-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Abrir ApexSwarm Control"; Filename: "{app}\windows\Abrir-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Detener ApexSwarm"; Filename: "{app}\windows\Detener-ApexSwarm.bat"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\windows\install_apexswarm_windows.ps1"" -LaunchAfterInstall"; Description: "Descargar motor GPU, pesos Inkling-2-Mini y abrir ApexSwarm Control"; Flags: postinstall nowait skipifsilent
