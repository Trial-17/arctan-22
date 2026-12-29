// Installe vraiment l'installeur DavinciClaude sur cette machine, ouvre l'application et l'essaie.
//   node tests/davinci_installer.test.mjs <installeur> [installeur précédent]
// Lancé par les workflows sur Mac Apple, Mac Intel et Windows, avant toute publication. Il ÉCRASE
// l'installation de la machine et la retire à la fin : à réserver aux machines de test.
import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, unlinkSync, writeFileSync } from "node:fs";
import { arch, homedir, tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { setTimeout as nap } from "node:timers/promises";

const [installer, previous] = process.argv.slice(2).filter(Boolean).map((file) => resolve(file));
const mac = process.platform === "darwin", PORT = 9333, { env } = process;
const folder = mac ? "/Applications/DavinciClaude.app" : join(env.ProgramFiles, "DavinciClaude", "app");
const exe = mac ? join(folder, "Contents", "MacOS", "DavinciClaude") : join(folder, "DavinciClaude.exe");
const plugins = mac ? "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Workflow Integration Plugins"
    : join(env.ProgramData, "Blackmagic Design", "DaVinci Resolve", "Support", "Workflow Integration Plugins");
const plugin = join(plugins, "davinciClaude");
const shortcut = mac ? null : join(env.ProgramData, "Microsoft", "Windows", "Start Menu", "Programs", "DavinciClaude.lnk");

const run = (file, args) => execFileSync(file, args, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"], timeout: 600_000 });
async function step(name, fn) {
    const start = Date.now();
    const said = await fn();
    console.log(`ok  ${name}  (${((Date.now() - start) / 1000).toFixed(1)} s)${said ? "  " + said : ""}`);
}
const install = (file) => (mac ? run("sudo", ["installer", "-pkg", file, "-target", "/"])
    : run(file, ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART", `/LOG=${join(tmpdir(), "davinciclaude-setup.log")}`]));
const running = () => {
    try { return mac ? run("pgrep", ["-f", `^${exe}`]).trim() : /DavinciClaude\.exe/i.test(run("tasklist", ["/FI", "IMAGENAME eq DavinciClaude.exe"])); } catch { return false; }
};
async function until(test, seconds, what) {
    for (let i = 0; i < seconds * 4; i++) { const value = await test(); if (value) return value; await nap(250); }
    throw new Error(`${what} : rien après ${seconds} s`);
}

/** Ouvre l'application et rend de quoi parler à sa fenêtre. */
async function open() {
    spawn(exe, [`--remote-debugging-port=${PORT}`], { detached: true, stdio: "ignore" }).unref();
    const page = await until(async () => {
        try { return (await (await fetch(`http://127.0.0.1:${PORT}/json`)).json()).find((p) => p.type === "page" && /index\.html/.test(p.url)); } catch { return null; }
    }, 90, "fenêtre de l'application");
    const socket = new WebSocket(page.webSocketDebuggerUrl);
    await new Promise((done, fail) => { socket.onopen = done; socket.onerror = fail; });
    let count = 0;
    return (code) => new Promise((done, fail) => {
        const id = ++count;
        const hear = ({ data }) => {
            const { id: from, result } = JSON.parse(data);
            if (from !== id) return;
            socket.removeEventListener("message", hear);
            result.exceptionDetails ? fail(new Error(result.exceptionDetails.exception?.description || result.exceptionDetails.text)) : done(result.result.value);
        };
        socket.addEventListener("message", hear);
        socket.send(JSON.stringify({ id, method: "Runtime.evaluate", params: { expression: `(async () => { ${code} })()`, awaitPromise: true, returnByValue: true } }));
    });
}
async function close(say) {
    await say("setTimeout(() => window.close(), 100)");
    await until(() => !running(), 20, "fermeture de l'application");
}

/** Répond comme bridge.lua : mêmes fichiers, avec la ligne vide que Resolve ajoute entre chaque ligne. */
function answering(dir) {
    const write = (name, lines) => writeFileSync(join(dir, name + ".txt"), lines.map((line) => line + "\r\n\r\n").join(""));
    write("session", ["essai-1", "1", "essai-1"]);
    let last = "";
    const timer = setInterval(() => {
        let lines;
        try { lines = readFileSync(join(dir, "request.txt"), "latin1").split(/\r?\n/).filter(Boolean); } catch { return; }
        if (lines[0] === last || lines[0] !== lines.at(-1) || lines[1] !== "essai-1") return;
        last = lines[0];
        write("ack", [last]);
        write("reply", [last, ...lines.slice(2, -1), last]);
    }, 10);
    return () => clearInterval(timer);
}

async function use(say) {
    await step("la fenêtre est bien celle de l'application", async () => {
        await until(() => say("return document.title"), 20, "page de l'application");
        const seen = await say("return { app: window.__RESOLVE_APP__, node: typeof require, title: document.title, arch: process.arch, electron: process.versions.electron, agent: navigator.userAgent }");
        assert.equal(seen.app, true);
        assert.equal(seen.node, "function");
        assert.equal(seen.title, "DavinciClaude");
        assert.match(seen.agent, /DavinciClaude\/\d/); // ce qui distingue l'application dans les journaux
        assert.equal(seen.arch, mac ? arch() : "x64"); // jamais Rosetta
        return `${seen.arch}, Electron ${seen.electron}`;
    });
    await step("le panneau se télécharge, sa signature est vérifiée, il s'affiche", async () => {
        const text = await until(() => say("return !document.getElementById('loading-screen') && document.body.innerText.trim()"), 60, "panneau");
        assert.doesNotMatch(text, /Global Error|Bundle incomplet/);
        return JSON.stringify(text.slice(0, 90));
    });
    await step("échange de fichiers avec Resolve", async () => {
        const dir = mkdtempSync(join(tmpdir(), "davinciclaude-")), where = JSON.stringify(dir);
        const call = "const { ipcRenderer } = require('electron');";
        assert.equal((await say(`${call} return await ipcRenderer.invoke('resolve', ${where}, '{}', 300)`)).code, "NOT_CONNECTED");
        const stop = answering(dir);
        const small = await say(`${call} const r = await ipcRenderer.invoke('resolve', ${where}, JSON.stringify({ text: 'Élodie 日本' }), 2000); return JSON.parse(r.reply).text`);
        assert.equal(small, "Élodie 日本");
        const big = await say(`${call} const text = 'é'.repeat(60000); const r = ipcRenderer.sendSync('resolve', ${where}, JSON.stringify({ text })); return JSON.parse(r.reply).text === text`);
        assert.equal(big, true);
        const each = await say(`${call} const t = performance.now(); for (let i = 0; i < 100; i++) { const r = ipcRenderer.sendSync('resolve', ${where}, JSON.stringify({ i })); if (JSON.parse(r.reply).i !== i) throw new Error('réponse mélangée ' + i); } return (performance.now() - t) / 100`);
        stop();
        assert.ok(each < 60, `${each} ms par échange`);
        const lost = await say(`${call} const t = performance.now(); const r = ipcRenderer.sendSync('resolve', ${where}, '{}', 500); return [r.code, performance.now() - t]`);
        assert.equal(lost[0], "NOT_CONNECTED");
        assert.ok(lost[1] < 3000);
        assert.ok(!existsSync(join(dir, "request.txt")), "une demande abandonnée ne doit pas rester");
        return `${each.toFixed(1)} ms par échange`;
    });
    await step("ouverte deux fois : une seule fenêtre", async () => {
        const second = spawn(exe, [], { stdio: "ignore" });
        await new Promise((done, fail) => { second.on("exit", done); setTimeout(() => fail(new Error("la seconde application reste ouverte")), 20_000).unref(); });
        assert.ok(running());
    });
}

function checkFiles() {
    for (const file of ["manifest.xml", "main.js", "preload.js", "index.html", join("js", "ota-loader.js")]) assert.ok(existsSync(join(plugin, file)), `plugin de Studio : ${file} manque`);
    assert.ok(existsSync(exe), "application absente");
    if (shortcut) assert.ok(existsSync(shortcut), "raccourci du menu Démarrer absent");
}

if (previous) await step("installer la version publiée avant celle-ci", () => { install(previous); assert.ok(existsSync(plugin)); });
await step("installer par-dessus", () => { install(installer); checkFiles(); });
if (mac) await step("signature et architectures", () => {
    run("codesign", ["--verify", "--deep", "--strict", folder]);
    const archs = run("lipo", ["-archs", exe]).trim();
    assert.match(archs, /x86_64/);
    assert.match(archs, /arm64/);
    assert.equal(run("stat", ["-f", "%Su", folder]).trim(), "root");
    return archs;
});
if (mac) await step("dossier de scripts du Resolve de l'App Store", () => {
    const file = "/Library/Application Support/Blackmagic Design/DaVinci Resolve/Fusion/Scripts/Utility/essai.txt";
    writeFileSync(file, "x"); // sans mot de passe, comme l'application
    unlinkSync(file);
});
if (env.SIGNED) await step("signature Windows", () => {
    for (const file of [installer, exe, join(env.ProgramFiles, "DavinciClaude", "unins000.exe")]) {
        assert.equal(run("pwsh", ["-NoProfile", "-Command", `(Get-AuthenticodeSignature -LiteralPath '${file}').Status`]).trim(), "Valid", file);
    }
});
let say = await open();
await use(say);
await step("réinstaller pendant qu'elle est ouverte", async () => {
    install(installer);
    checkFiles();
    await until(() => !running(), 20, "fermeture de l'ancienne application");
});
say = await open();
await use(say);
await step("fermer la fenêtre quitte l'application", () => close(say));
await step("retirer", async () => {
    if (mac) { run("sudo", ["rm", "-rf", folder, plugin]); return; }
    const script = join(env.APPDATA, "Blackmagic Design", "DaVinci Resolve", "Support", "Fusion", "Scripts", "Utility", "DavinciClaude.lua");
    say = await open(); // ouverte pendant la désinstallation, comme chez un client
    run(join(env.ProgramFiles, "DavinciClaude", "unins000.exe"), ["/VERYSILENT", "/SUPPRESSMSGBOXES", "/NORESTART"]);
    await until(() => !existsSync(folder) && !existsSync(plugin) && !existsSync(shortcut), 60, "désinstallation");
    assert.ok(!running() && !existsSync(script));
    assert.ok(existsSync(join(homedir(), "Documents", "DaVinciGPT")), "les fichiers du client doivent rester");
});
console.log("\nInstalleur bon.");
process.exit(0);
