// Installe vraiment AEclaude sur cette machine, le réinstalle par-dessus un fichier parasite, puis le retire.
//   node tests/aeclaude_installer.test.mjs <installeur>
// Lancé par les workflows sur Mac Apple, Mac Intel et Windows avant toute publication : à réserver aux machines de test.
// After Effects n'y est pas : l'ouverture du panneau s'essaie à la main.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, readdirSync, readFileSync, writeFileSync } from "node:fs";
import { join, resolve } from "node:path";

const installer = resolve(process.argv[2]), mac = process.platform === "darwin", { env } = process;
const folder = mac ? "/Library/Application Support/Adobe/CEP/extensions/AEclaude" : join(env.CommonProgramFiles, "Adobe", "CEP", "extensions", "AEclaude");
const source = resolve(import.meta.dirname, "../frontend/AEclaude");
const run = (file, args) => execFileSync(file, args, { encoding: "utf8", stdio: ["ignore", "pipe", "inherit"], timeout: 300_000 });
const quiet = ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"];
const install = () => (mac ? run("sudo", ["installer", "-pkg", installer, "-target", "/"]) : run(installer, quiet));
const files = (dir) => readdirSync(dir, { recursive: true, withFileTypes: true }).filter((f) => f.isFile()).map((f) => join(f.parentPath, f.name).slice(dir.length + 1).replaceAll("\\", "/")).sort();
const text = (path) => readFileSync(path, "utf8").replaceAll("\r\n", "\n");

function check(when) {
    const wanted = files(source), got = files(folder);
    // Le contenu du dépôt, plus la signature d'Adobe, et rien d'autre : un fichier de trop la rend fausse.
    assert.deepEqual(got.filter((f) => f !== "mimetype" && f !== "META-INF/signatures.xml"), wanted, when);
    assert.ok(got.includes("META-INF/signatures.xml"), "extension signée");
    for (const file of wanted) assert.equal(text(join(folder, file)), text(join(source, file)), file);
    assert.match(text(join(folder, "CSXS/manifest.xml")), /<Host Name="AEFT"/);
    console.log(`ok  ${when} : ${got.length} fichiers`);
}

if (!mac && env.SIGNED) {
    const signature = run("powershell", ["-NoProfile", "-Command", `(Get-AuthenticodeSignature '${installer}').Status`]).trim();
    assert.equal(signature, "Valid", "signature de l'installeur");
}
install();
check("installé");
const stray = join(folder, "ancien.js");
if (mac) run("sudo", ["touch", stray]); else writeFileSync(stray, "");
install();
check("réinstallé");
if (mac) run("sudo", ["rm", "-rf", folder]);
else {
    const uninstaller = join(env.ProgramFiles, "AEclaude", "unins000.exe");
    assert.ok(existsSync(uninstaller), "désinstalleur");
    run(uninstaller, quiet);
    for (let i = 0; i < 60 && existsSync(folder); i++) Atomics.wait(new Int32Array(new SharedArrayBuffer(4)), 0, 0, 500); // il rend la main avant la fin
}
assert.ok(!existsSync(folder), "retiré");
console.log("ok  retiré");
