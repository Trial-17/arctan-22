; Installeur Windows AEclaude, le panneau pour After Effects (Inno Setup 6).
; La version est passée par le workflow : ISCC /DAppVer=1.0.N
; Contenu installé : frontend/AEclaude, fabriqué dans le dépôt principal (yarn build:aftereffects). Ne pas le modifier ici.

#ifndef AppVer
  #define AppVer "1.0.0"
#endif
#define AppName "AEclaude"
#define SiteUrl "https://www.aeclaude.com"
#define DocsUrl "https://docs.premierecopilot.com/getting-started/introduction"
#define Assets "installer_assets\aftereffects"

[Code]
// Réinstallation propre : un fichier d'une version précédente rendrait la signature de l'extension fausse.
procedure CurStepChanged(CurStep: TSetupStep);
begin
  if (CurStep = ssInstall) and DirExists(ExpandConstant('{app}')) then
    DelTree(ExpandConstant('{app}'), True, True, True);
end;


[Setup]
#ifdef SIGN
; Signature Azure pendant la compilation (workflow : ISCC /DSIGN /Sazsign=...) :
; Setup.exe, sa copie temporaire .tmp et le désinstalleur sont tous signés.
SignTool=azsign
SignedUninstaller=yes
#endif
AppId={{FC137CF8-4D9A-4A87-86FF-813B124050CF}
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
DefaultDirName={commoncf}\Adobe\CEP\extensions\AEclaude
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
OutputBaseFilename=AEclaude-Setup
Compression=lzma2
SolidCompression=yes
ArchitecturesInstallIn64BitMode=x64compatible


[Languages]
Name: "en"; MessagesFile: "compiler:Default.isl"
Name: "fr"; MessagesFile: "compiler:Languages\French.isl"
Name: "de"; MessagesFile: "compiler:Languages\German.isl"
Name: "es"; MessagesFile: "compiler:Languages\Spanish.isl"
Name: "pt"; MessagesFile: "compiler:Languages\BrazilianPortuguese.isl"
Name: "ja"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "ko"; MessagesFile: "compiler:Languages\Korean.isl"


[Messages]
en.WelcomeLabel2=This will install [name] on your computer.%n%nPlease close After Effects before continuing.
fr.WelcomeLabel2=[name] va être installé sur votre ordinateur.%n%nFermez After Effects avant de continuer.
de.WelcomeLabel2=[name] wird jetzt auf Ihrem Computer installiert.%n%nBitte schließen Sie After Effects, bevor Sie fortfahren.
es.WelcomeLabel2=Se instalará [name] en tu ordenador.%n%nCierra After Effects antes de continuar.
pt.WelcomeLabel2=O [name] será instalado no seu computador.%n%nFeche o After Effects antes de continuar.
ja.WelcomeLabel2=[name] をこのコンピューターにインストールします。%n%n続行する前に After Effects を終了してください。
ko.WelcomeLabel2=[name]을(를) 이 컴퓨터에 설치합니다.%n%n계속하기 전에 After Effects를 종료하세요.

en.FinishedHeadingLabel=[name] is ready
fr.FinishedHeadingLabel=[name] est prêt
de.FinishedHeadingLabel=[name] ist bereit
es.FinishedHeadingLabel=[name] está listo
pt.FinishedHeadingLabel=O [name] está pronto
ja.FinishedHeadingLabel=[name] の準備ができました
ko.FinishedHeadingLabel=[name] 준비 완료

en.FinishedLabel=To open it:%n%n1. Launch After Effects (restart it if it was open).%n2. Go to Window > Extensions > AEclaude.%n3. Sign in, and choose a tool.
fr.FinishedLabel=Pour l'ouvrir :%n%n1. Lancez After Effects (redémarrez-le s'il était ouvert).%n2. Allez dans Fenêtre > Extensions > AEclaude.%n3. Connectez-vous et choisissez un outil.
de.FinishedLabel=So öffnen Sie es:%n%n1. Starten Sie After Effects (neu starten, falls es geöffnet war).%n2. Öffnen Sie Fenster > Erweiterungen > AEclaude.%n3. Melden Sie sich an und wählen Sie ein Tool.
es.FinishedLabel=Para abrirlo:%n%n1. Abre After Effects (reinícialo si estaba abierto).%n2. Ve a Ventana > Extensiones > AEclaude.%n3. Inicia sesión y elige una herramienta.
pt.FinishedLabel=Para abrir:%n%n1. Abra o After Effects (reinicie se ele estava aberto).%n2. Vá em Janela > Extensões > AEclaude.%n3. Faça login e escolha uma ferramenta.
ja.FinishedLabel=開き方:%n%n1. After Effects を起動します（起動中の場合は再起動）。%n2. ウィンドウ > エクステンション > AEclaude を選びます。%n3. サインインして、ツールを選びます。
ko.FinishedLabel=여는 방법:%n%n1. After Effects를 실행합니다(열려 있었다면 다시 시작).%n2. 창 > 확장 > AEclaude를 선택합니다.%n3. 로그인하고 도구를 선택합니다.


[CustomMessages]
en.OpenGuide=Open the getting started guide
fr.OpenGuide=Ouvrir le guide de démarrage
de.OpenGuide=Einstiegsanleitung öffnen
es.OpenGuide=Abrir la guía de inicio
pt.OpenGuide=Abrir o guia de introdução
ja.OpenGuide=はじめにガイドを開く
ko.OpenGuide=시작 가이드 열기


[Registry]
Root: HKCU; Subkey: "Software\Adobe\CSXS.12"; ValueType: string; ValueName: "PlayerDebugMode"; ValueData: "1"
Root: HKCU; Subkey: "Software\Adobe\CSXS.11"; ValueType: string; ValueName: "PlayerDebugMode"; ValueData: "1"


[Files]
; Extension CEP
Source: "build\pkg_payload\*"; DestDir: "{app}"; Flags: recursesubdirs createallsubdirs


[Run]
Filename: "{#DocsUrl}"; Description: "{cm:OpenGuide}"; Flags: postinstall shellexec nowait skipifsilent unchecked

