/*
 * app.js : le panneau DaVinci ouvert comme une application, pour Resolve gratuit.
 *
 * Resolve gratuit ne charge pas les plugins. L'application est donc le plugin de Studio (même
 * main.js, même index.html) plus ce fichier, qui échange des textes avec le script que le client
 * lance dans Resolve. Tout le reste vient du panneau, donc à distance : le script Lua, ce que
 * disent les textes et l'écran d'attente (src/js/main/services/resolveBridge/).
 *
 * Rien ici ne doit avoir besoin de changer : le corriger demande au client de réinstaller.
 * C'est au process principal parce que lui seul peut attendre Resolve sans figer la fenêtre.
 */
const fs = require('fs');
const path = require('path');

const LINE_MAX = 60000; // Lua lit 65 535 octets par ligne au plus
const PICK_UP_MS = 4000;
const ANSWER_MS = 10 * 60 * 1000;
const nap = (ms) => new Promise((done) => setTimeout(done, ms));
const failure = (code, message) => Object.assign(new Error(message), { code });

/** Lignes d'un fichier entier (première et dernière identiques), sinon null : pas encore là, ou tenu par Lua. */
function lines(dir, name) {
    try {
        const all = fs.readFileSync(path.join(dir, name + '.txt'), 'latin1').split(/\r?\n/).filter(Boolean);
        return name === 'ack' || (all.length > 1 && all[0] === all[all.length - 1]) ? all : null;
    } catch { return null; }
}

let count = 0;
async function exchange(dir, body, pickUpMs = PICK_UP_MS) {
    const session = lines(dir, 'session');
    if (!session) throw failure('NOT_CONNECTED', 'no script is running in DaVinci Resolve');
    const id = `${process.pid}.${Date.now().toString(36)}.${++count}`;
    const text = body.replace(/[\u007f-\uffff]/g, (c) => '\\u' + c.charCodeAt(0).toString(16).padStart(4, '0'));
    const request = [id, session[0]];
    for (let i = 0; i < text.length; i += LINE_MAX) request.push(text.slice(i, i + LINE_MAX));
    request.push(id);

    // Écrit à côté puis renommé : Lua ne voit jamais une demande à moitié écrite.
    const file = path.join(dir, 'request.txt');
    fs.writeFileSync(file + '.tmp', request.join('\n') + '\n', { mode: 0o600 });
    for (let tries = 0; ; tries++) {
        try { fs.renameSync(file + '.tmp', file); break; } catch (e) {
            if (tries > 40) throw e;
            await nap(25); // Windows : Lua ou l'antivirus tient le fichier
        }
    }

    const drop = () => { try { fs.unlinkSync(file); } catch { /* déjà partie */ } };
    const start = Date.now();
    for (let taken = false; ;) {
        const reply = lines(dir, 'reply');
        if (reply && reply[0] === id) { drop(); return reply.slice(1, -1).join(''); }
        const waited = Date.now() - start;
        if (!taken && waited > 50) taken = (lines(dir, 'ack') || [])[0] === id;
        if (!taken && waited > pickUpMs) {
            drop(); // Resolve ne doit pas l'exécuter plus tard, sans personne pour lire la réponse
            throw failure('NOT_CONNECTED', 'the script in DaVinci Resolve does not answer');
        }
        if (waited > ANSWER_MS) throw failure('TIMEOUT', 'DaVinci Resolve did not answer');
        await nap(waited < 400 ? 2 : 20);
    }
}

/** Une demande à la fois : il n'y a qu'une boîte. */
let queue = Promise.resolve();
function send(dir, body, pickUpMs) {
    const run = () => exchange(dir, body, pickUpMs);
    queue = queue.then(run, run);
    return queue.then((reply) => ({ reply }), (e) => ({ error: e.message, code: e.code || 'FAILED' }));
}

function start() {
    const { app, BrowserWindow, ipcMain, Menu } = require('electron');
    // Une seule fenêtre : deux se voleraient leurs réponses.
    if (!app.requestSingleInstanceLock()) { app.quit(); return; }
    app.on('second-instance', () => {
        const [win] = BrowserWindow.getAllWindows();
        if (win) { if (win.isMinimized()) win.restore(); win.focus(); }
    });
    // sendSync pour les fonctions hôte (elles attendent leur réponse), invoke pour l'écran d'attente.
    ipcMain.on('resolve', async (event, dir, body, pickUpMs) => { event.returnValue = await send(dir, body, pickUpMs); });
    ipcMain.handle('resolve', (_event, dir, body, pickUpMs) => send(dir, body, pickUpMs));
    if (process.platform !== 'darwin') Menu.setApplicationMenu(null); // le menu d'Electron (File, Edit…) ne sert à rien ici
    require('./main.js');
}

if (process.versions.electron) start();
module.exports = { send };
