// Construit DavinciClaude.app (Apple et Intel dans le même fichier) ou DavinciClaude.exe (x64).
//   node build.mjs <version> [identité de signature Mac]      -> ../../build/app/DavinciClaude-<plateforme>-<arch>/
//
// L'application est le plugin de Resolve Studio (../davinciClaude) plus app.js et preload.js, pour
// Resolve gratuit qui ne charge pas les plugins. Ces deux fichiers sont copiés de PremiereGPT,
// front/davinci/free/ : les corriger là-bas.
import { packager } from "@electron/packager";
import { cpSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";

// Même famille que l'Electron de Resolve (31 à 36). La 44 retire `clipboard` de la fenêtre : le panneau s'en sert.
const ELECTRON = "43.10.1";
const NAME = "DavinciClaude";
const [version, identity] = process.argv.slice(2);
if (!/^\d+\.\d+\.\d+$/.test(version || "")) throw new Error("usage : node build.mjs <x.y.z> [identité]");

const here = import.meta.dirname, root = join(here, "..", ".."), out = join(root, "build", "app"), dir = join(root, "build", "app-source");
rmSync(dir, { recursive: true, force: true });
mkdirSync(dir, { recursive: true });
for (const file of ["main.js", "index.html", "library_davinci.js", "js"]) cpSync(join(here, "..", "davinciClaude", file), join(dir, file), { recursive: true });
for (const file of ["app.js", "preload.js"]) cpSync(join(here, file), join(dir, file));
writeFileSync(join(dir, "package.json"), JSON.stringify({ name: "davinciclaude", productName: NAME, version, main: "app.js" }));

const mac = process.platform === "darwin", assets = join(root, "installer_assets", "davinci");
const [result] = await packager({
    dir, out, overwrite: true, prune: false,
    name: NAME, appVersion: version, buildVersion: version, electronVersion: ELECTRON,
    platform: process.platform, arch: mac ? "universal" : "x64",
    icon: join(assets, mac ? "app.icns" : "setup.ico"),
    appBundleId: "com.premierecopilot.davinciclaude.app", appCategoryType: "public.app-category.video",
    ...(identity && { osxSign: { identity, continueOnError: false } }),
    win32metadata: { CompanyName: NAME, ProductName: NAME, FileDescription: NAME },
});
console.log(result);
