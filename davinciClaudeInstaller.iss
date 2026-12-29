; Installeur Windows DavinciClaude (Inno Setup 6).
; La version est passée par le workflow : ISCC /DAppVer=2.0.N
; Le dossier du plugin reste "davinciClaude" : c'est le nom que Resolve charge.

#ifndef AppVer
  #define AppVer "2.0.0"
#endif
#define AppName "DavinciClaude"
#define SiteUrl "https://www.davinciclaude.com"
#define DocsUrl "https://docs.premierecopilot.com/getting-started/introduction"
#define Assets "installer_assets\davinci"
; L'application, pour Resolve gratuit qui ne charge pas les plugins. {app} reste le dossier du plugin :
; c'est ce que les installations déjà faites ont enregistré.
#define DesktopApp "{autopf}\DavinciClaude\app"
#ifdef SIGN
  #define Signed "signonce"
#else
  #define Signed ""
#endif

[Code]
// Ferme l'application avant la mise à jour. Pas CloseApplications : Windows échoue à la fermer (mesuré), et
// ce réglage fermerait aussi tout autre programme qui tient un de nos fichiers, Resolve compris.
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Code: Integer;
begin
  if Exec(ExpandConstant('{sys}\taskkill.exe'), '/F /T /IM DavinciClaude.exe', '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0) then
    Sleep(1000);
  Result := '';
end;


procedure CurStepChanged(CurStep: TSetupStep);
var
  PluginsDir: String;
begin
  if CurStep = ssInstall then
  begin
    PluginsDir := ExpandConstant('{commonappdata}\Blackmagic Design\DaVinci Resolve\Support\Workflow Integration Plugins');

    // Supprime la version précédente (réinstallation propre)
    if DirExists(PluginsDir + '\davinciClaude') then
      DelTree(PluginsDir + '\davinciClaude', True, True, True);

    // Supprime l'ancien plugin DavinciGPT (migration vers davinciClaude)
    if DirExists(PluginsDir + '\DavinciGPT') then
      DelTree(PluginsDir + '\DavinciGPT', True, True, True);

    // Application : dossier propre à chaque version.
    DelTree(ExpandConstant('{#DesktopApp}'), True, True, True);
  end;
end;


[Setup]
#ifdef SIGN
; Signature Azure pendant la compilation (workflow : ISCC /DSIGN /Sazsign=...) :
; Setup.exe, sa copie temporaire .tmp et le désinstalleur sont tous signés.
SignTool=azsign
SignedUninstaller=yes
#endif
AppId={{46A2D2FF-4D9D-4A44-80CE-357815CB3B57}
AppName={#AppName}
AppVersion={#AppVer}
AppVerName={#AppName} {#AppVer}
AppPublisher={#AppName}
AppPublisherURL={#SiteUrl}
AppSupportURL={#SiteUrl}
AppUpdatesURL={#SiteUrl}/download
VersionInfoVersion={#AppVer}
VersionInfoProductName={#AppName}
VersionInfoDescription={#AppName} Setup
DefaultDirName={commonappdata}\Blackmagic Design\DaVinci Resolve\Support\Workflow Integration Plugins\davinciClaude
DisableDirPage=yes
DisableProgramGroupPage=yes
DisableReadyPage=yes
DisableWelcomePage=no
ShowLanguageDialog=no
LanguageDetectionMethod=uilanguage
Uninstallable=yes
UninstallFilesDir={autopf}\{#AppName}
UninstallDisplayName={#AppName}
UninstallDisplayIcon={uninstallexe}
SetupIconFile={#Assets}\setup.ico
WizardStyle=modern
WizardImageFile={#Assets}\wizard_100.bmp,{#Assets}\wizard_150.bmp,{#Assets}\wizard_200.bmp
WizardSmallImageFile={#Assets}\wizard_small_100.bmp,{#Assets}\wizard_small_150.bmp,{#Assets}\wizard_small_200.bmp
WizardImageStretch=no
OutputDir=Output
OutputBaseFilename=davinciClaude-Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
CloseApplications=no


[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "ko"; MessagesFile: "compiler:Languages\Korean.isl"


[Messages]
en.WelcomeLabel2=This will install [name] on your computer.%n%nPlease close DaVinci Resolve before continuing.
fr.WelcomeLabel2=[name] va être installé sur votre ordinateur.%n%nFermez DaVinci Resolve avant de continuer.
de.WelcomeLabel2=[name] wird jetzt auf Ihrem Computer installiert.%n%nBitte schließen Sie DaVinci Resolve, bevor Sie fortfahren.
es.WelcomeLabel2=Se instalará [name] en tu ordenador.%n%nCierra DaVinci Resolve antes de continuar.
pt.WelcomeLabel2=O [name] será instalado no seu computador.%n%nFeche o DaVinci Resolve antes de continuar.
ja.WelcomeLabel2=[name] をこのコンピューターにインストールします。%n%n続行する前に DaVinci Resolve を終了してください。
ko.WelcomeLabel2=[name]을(를) 이 컴퓨터에 설치합니다.%n%n계속하기 전에 DaVinci Resolve를 종료하세요.

en.FinishedHeadingLabel=[name] is ready
fr.FinishedHeadingLabel=[name] est prêt
de.FinishedHeadingLabel=[name] ist bereit
es.FinishedHeadingLabel=[name] está listo
pt.FinishedHeadingLabel=O [name] está pronto
ja.FinishedHeadingLabel=[name] の準備ができました
ko.FinishedHeadingLabel=[name] 준비 완료

; Menus Resolve laissés en anglais : ce sont les libellés de l'interface par défaut.
en.FinishedLabel=DaVinci Resolve (free): open DavinciClaude from the Start menu, it shows you the next step.%n%nDaVinci Resolve Studio: restart Resolve, then go to Workspace > Workflow Integrations > davinciClaude.
fr.FinishedLabel=DaVinci Resolve gratuit : ouvrez DavinciClaude dans le menu Démarrer, il vous montre la suite.%n%nDaVinci Resolve Studio : redémarrez Resolve, puis allez dans Workspace > Workflow Integrations > davinciClaude.
de.FinishedLabel=DaVinci Resolve (kostenlos): Öffnen Sie DavinciClaude im Startmenü, dort sehen Sie den nächsten Schritt.%n%nDaVinci Resolve Studio: Starten Sie Resolve neu und öffnen Sie dann Workspace > Workflow Integrations > davinciClaude.
es.FinishedLabel=DaVinci Resolve gratuito: abre DavinciClaude en el menú Inicio, te muestra el siguiente paso.%n%nDaVinci Resolve Studio: reinicia Resolve y ve a Workspace > Workflow Integrations > davinciClaude.
pt.FinishedLabel=DaVinci Resolve gratuito: abra o DavinciClaude no menu Iniciar, ele mostra o próximo passo.%n%nDaVinci Resolve Studio: reinicie o Resolve e vá em Workspace > Workflow Integrations > davinciClaude.
ja.FinishedLabel=DaVinci Resolve（無料版）: スタートメニューから DavinciClaude を開くと、次の手順が表示されます。%n%nDaVinci Resolve Studio: Resolve を再起動し、Workspace > Workflow Integrations > davinciClaude を選びます。
ko.FinishedLabel=DaVinci Resolve(무료): 시작 메뉴에서 DavinciClaude를 열면 다음 단계가 표시됩니다.%n%nDaVinci Resolve Studio: Resolve를 다시 시작한 다음 Workspace > Workflow Integrations > davinciClaude를 선택합니다.


[CustomMessages]
en.OpenApp=Open DavinciClaude (free version of Resolve)
en.OpenGuide=Open the getting started guide
fr.OpenApp=Ouvrir DavinciClaude (version gratuite de Resolve)
fr.OpenGuide=Ouvrir le guide de démarrage
de.OpenApp=DavinciClaude öffnen (kostenlose Version von Resolve)
de.OpenGuide=Einstiegsanleitung öffnen
es.OpenApp=Abrir DavinciClaude (versión gratuita de Resolve)
es.OpenGuide=Abrir la guía de inicio
pt.OpenApp=Abrir o DavinciClaude (versão gratuita do Resolve)
pt.OpenGuide=Abrir o guia de introdução
ja.OpenApp=DavinciClaude を開く（Resolve 無料版）
ja.OpenGuide=はじめにガイドを開く
ko.OpenApp=DavinciClaude 열기(Resolve 무료 버전)
ko.OpenGuide=시작 가이드 열기


[Files]
Source: "build\pkg_payload\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs
Source: "build\app\DavinciClaude-win32-x64\*.exe"; DestDir: "{#DesktopApp}"; Flags: ignoreversion {#Signed}
Source: "build\app\DavinciClaude-win32-x64\*.dll"; DestDir: "{#DesktopApp}"; Flags: ignoreversion {#Signed}
Source: "build\app\DavinciClaude-win32-x64\*"; Excludes: "\*.exe,\*.dll"; DestDir: "{#DesktopApp}"; Flags: ignoreversion recursesubdirs createallsubdirs


[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{#DesktopApp}\DavinciClaude.exe"


[Run]
Filename: "{#DesktopApp}\DavinciClaude.exe"; Description: "{cm:OpenApp}"; Flags: postinstall nowait skipifsilent unchecked
Filename: "{#DocsUrl}"; Description: "{cm:OpenGuide}"; Flags: postinstall shellexec nowait skipifsilent unchecked


[UninstallRun]
Filename: "{sys}\taskkill.exe"; Parameters: "/F /T /IM DavinciClaude.exe"; Flags: runhidden; RunOnceId: "CloseApp"


; Le script que l'application pose dans le menu de Resolve (Workspace > Scripts).
[UninstallDelete]
Type: files; Name: "{userappdata}\Blackmagic Design\DaVinci Resolve\Support\Fusion\Scripts\Utility\DavinciClaude.lua"


; NB : dossiers de données volontairement conservés en "DaVinciGPT" : le bundle
; applicatif servi par l'API écrit en dur dans ~/Documents/DaVinciGPT (getDocumentsBase).
; À renommer en davinciClaude uniquement le jour où le bundle DaVinci dédié change ce chemin.
[Dirs]
Name: "{userdocs}\DaVinciGPT"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\audio_sync"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\image_generation"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\matplotlib_cache"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\music_analysis"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\rush_db"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\script"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\seq_preset"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\sfx"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\temp"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\thumbnails"; Flags: uninsneveruninstall
Name: "{userdocs}\DaVinciGPT\transcription_analysis"; Flags: uninsneveruninstall
