; Inno Setup script to build ApexSwarm-Windows-Setup-0.3.2.exe (Windows 10/11 x64)
[Setup]
AppName=ApexSwarm Control
AppVersion=0.3.2
AppPublisher=ApexSwarm
DefaultDirName={localappdata}\ApexSwarm\bundle
DefaultGroupName=ApexSwarm Control
OutputDir=..\output\apps
OutputBaseFilename=ApexSwarm-Windows-Setup-0.3.2
SetupIconFile=ApexSwarmControl.ico
Compression=lzma2
SolidCompression=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible

[Files]
Source: "..\inkling_lab\*.py"; DestDir: "{app}\inkling_lab"; Flags: ignoreversion
Source: "..\inkling_lab\web_ui.html"; DestDir: "{app}\inkling_lab"; Flags: ignoreversion
Source: "..\scripts\*.py"; DestDir: "{app}\scripts"; Flags: ignoreversion
Source: "..\assets\*"; DestDir: "{app}\assets"; Flags: ignoreversion recursesubdirs createallsubdirs skipifsourcedoesntexist
Source: "ApexSwarm Control.exe"; DestDir: "{app}\windows"; Flags: ignoreversion skipifsourcedoesntexist
Source: "*.ps1"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "*.bat"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "ApexSwarmControl.ico"; DestDir: "{app}\windows"; Flags: ignoreversion
Source: "LEEME_WINDOWS.txt"; DestDir: "{app}"; Flags: ignoreversion

[Icons]
Name: "{group}\ApexSwarm Control"; Filename: "{localappdata}\ApexSwarm\ApexSwarm Control.exe"; WorkingDir: "{localappdata}\ApexSwarm"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Instalar y Configurar ApexSwarm"; Filename: "{app}\windows\Instalar-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\OpenCode 2 (ApexSwarm)"; Filename: "{app}\windows\Abrir-OpenCode-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Oh My Pi - OMP (ApexSwarm)"; Filename: "{app}\windows\Abrir-OMP-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Pi Coding Agent (ApexSwarm)"; Filename: "{app}\windows\Abrir-Pi-ApexSwarm.bat"; IconFilename: "{app}\windows\ApexSwarmControl.ico"
Name: "{group}\Detener ApexSwarm"; Filename: "{app}\windows\Detener-ApexSwarm.bat"

[Run]
Filename: "powershell.exe"; Parameters: "-NoProfile -ExecutionPolicy Bypass -File ""{app}\windows\install_apexswarm_windows.ps1"" -LaunchAfterInstall"; Description: "Configurar motor GPU, descargar pesos Inkling-2-Mini y abrir ApexSwarm Control"; Flags: postinstall nowait skipifsilent
