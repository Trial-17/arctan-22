/*
 * Vérification du bundle OTA par le chargeur installé (audit sécurité du 09/12/2026).
 *
 * Source unique, copiée telle quelle à côté de chaque chargeur installé :
 *   - Premiere : arctan-22/frontend/PremiereGPTBeta/lib/ota-loader.js
 *   - DaVinci  : arctan-22/frontend/davinciClaude/js/ota-loader.js et front/davinci/
 * avec nacl.min.js (tweetnacl 1.0.3, domaine public, sha1 npm ac0af716…).
 *
 * Le bundle reçu de l'API n'est exécuté que s'il porte une signature Ed25519 de
 * la CI (back/ota.py, back/deploy/ota_sign.py) valide pour la clé publique
 * ci-dessous, et si ses empreintes correspondent aux octets reçus. Sinon : le
 * dernier bundle vérifié, gardé sur disque, est chargé (un déploiement non signé
 * ou une API compromise ne fait pas tomber le panneau, il ne le met pas à jour).
 * Ensuite `window.__pgptOta` permet au panneau de vérifier de la même façon le
 * code hôte et les modèles qu'il reçoit (services/otaVerify.ts).
 *
 * Écrit pour Chromium 74+ (CEP 10) sans transpilation. Node est disponible dans
 * les deux hôtes (CEP --enable-nodejs --mixed-context, Electron nodeIntegration).
 */
(function () {
    "use strict";

    // Clé publique de signature (seed privé : secret GitHub OTA_SIGNING_KEY).
    var PUBLIC_KEY_B64 = "/vS8pY+qUGmeP7S+mcQFBi6LH9hOhwjDBgMrhD2qdKI=";
    var MANIFEST_VERSION = 1;
    var FETCH_TIMEOUT_MS = 30000;

    function nodeRequire(name) {
        try {
            var r = (typeof window !== "undefined" && window.require) || (typeof require === "function" ? require : null);
            return r ? r(name) : null;
        } catch (e) {
            return null;
        }
    }

    function b64ToBytes(b64) {
        var bin = atob(String(b64 || ""));
        var out = new Uint8Array(bin.length);
        for (var i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
        return out;
    }

    function bytesToHex(buf) {
        var bytes = new Uint8Array(buf);
        var s = "";
        for (var i = 0; i < bytes.length; i++) s += (bytes[i] < 16 ? "0" : "") + bytes[i].toString(16);
        return s;
    }

    var PUBLIC_KEY = b64ToBytes(PUBLIC_KEY_B64);

    /** tweetnacl : sur `window.nacl` dans une page simple, mais quand Node est
     *  injecté dans la page (Electron nodeIntegration, CEP --mixed-context),
     *  nacl.min.js s'attache au `module.exports` partagé de la page. */
    function nacl() {
        if (window.nacl && window.nacl.sign) return window.nacl;
        /* global module */
        if (typeof module !== "undefined" && module && module.exports && module.exports.sign && module.exports.sign.detached) {
            return module.exports;
        }
        throw new Error("signature library missing");
    }

    /** sha256 (hex) des octets UTF-8 d'une chaîne. */
    function sha256(text) {
        var crypto = nodeRequire("crypto");
        if (crypto && crypto.createHash) {
            return Promise.resolve(crypto.createHash("sha256").update(String(text), "utf8").digest("hex"));
        }
        var data = new TextEncoder().encode(String(text));
        return window.crypto.subtle.digest("SHA-256", data).then(bytesToHex);
    }

    /** {manifest, signature} (base64) signé par la CI → manifeste, ou null. */
    function verifyManifest(entry, kind) {
        try {
            if (!entry || typeof entry.manifest !== "string" || typeof entry.signature !== "string") return null;
            var msg = b64ToBytes(entry.manifest);
            var sig = b64ToBytes(entry.signature);
            if (sig.length !== 64 || !nacl().sign.detached.verify(msg, sig, PUBLIC_KEY)) return null;
            var manifest = JSON.parse(new TextDecoder("utf-8").decode(msg));
            if (!manifest || manifest.v !== MANIFEST_VERSION || manifest.kind !== kind) return null;
            return manifest;
        } catch (e) {
            return null;
        }
    }

    /** Le bundle est-il signé et intact ? Rend son manifeste, ou null. */
    function verifyBundle(bundle) {
        if (!bundle || typeof bundle.js !== "string" || typeof bundle.html !== "string") return Promise.resolve(null);
        var manifest = verifyManifest(bundle.ota, "bundle");
        if (!manifest || !manifest.sha256) return Promise.resolve(null);
        var parts = ["html", "css", "js"];
        return Promise.all(parts.map(function (k) { return sha256(bundle[k] || ""); })).then(function (hashes) {
            for (var i = 0; i < parts.length; i++) {
                if (hashes[i] !== manifest.sha256[parts[i]]) return null;
            }
            return manifest;
        });
    }

    // ── Dernier bundle vérifié, sur disque (dossier de données de l'utilisateur) ──
    function cacheFile(name) {
        var os = nodeRequire("os"), path = nodeRequire("path");
        if (!os || !path) return null;
        var proc = typeof process !== "undefined" ? process : nodeRequire("process");
        if (!proc) return null;
        var base = proc.platform === "win32"
            ? (proc.env.APPDATA || path.join(os.homedir(), "AppData", "Roaming"))
            : path.join(os.homedir(), "Library", "Application Support");
        return path.join(base, "PremiereGPT", "ota", name + ".json");
    }

    function readCache(name) {
        try {
            var fs = nodeRequire("fs"), file = cacheFile(name);
            if (!fs || !file || !fs.existsSync(file)) return null;
            return JSON.parse(fs.readFileSync(file, "utf8"));
        } catch (e) {
            return null;
        }
    }

    function writeCache(name, bundle) {
        try {
            var fs = nodeRequire("fs"), path = nodeRequire("path"), file = cacheFile(name);
            if (!fs || !file) return;
            var previous = readCache(name);
            if (previous && previous.ota && bundle.ota && previous.ota.manifest === bundle.ota.manifest) return;
            fs.mkdirSync(path.dirname(file), { recursive: true });
            var tmp = file + ".tmp";
            fs.writeFile(tmp, JSON.stringify({ html: bundle.html, css: bundle.css, js: bundle.js, ota: bundle.ota }), "utf8", function (err) {
                if (!err) fs.rename(tmp, file, function () { /* best effort */ });
            });
        } catch (e) { /* le cache est un filet, jamais bloquant */ }
    }

    function fetchJson(url) {
        return new Promise(function (resolve, reject) {
            var done = false;
            var timer = setTimeout(function () { if (!done) { done = true; reject(new Error("Request timed out")); } }, FETCH_TIMEOUT_MS);
            fetch(url, { cache: "no-store" }).then(function (response) {
                if (!response.ok) throw new Error("HTTP Error: " + response.status);
                return response.json();
            }).then(function (json) {
                if (!done) { done = true; clearTimeout(timer); resolve(json); }
            }, function (err) {
                if (!done) { done = true; clearTimeout(timer); reject(err); }
            });
        });
    }

    function expose(status) {
        if (window.__pgptOta) return;
        Object.defineProperty(window, "__pgptOta", {
            value: Object.freeze({
                version: 1,
                publicKey: PUBLIC_KEY_B64,
                status: Object.freeze(status),
                verifyManifest: verifyManifest,
                sha256: sha256,
            }),
            writable: false, configurable: false, enumerable: false,
        });
    }

    /**
     * Bundle à injecter : celui de l'API s'il est vérifié, sinon le dernier vérifié.
     * Lève si aucun des deux (réseau coupé sans cache, ou rien de vérifiable).
     * `status` dit au panneau d'où vient le bundle, pour qu'il le remonte.
     */
    function load(url, cacheName) {
        var name = cacheName || "bundle";
        return fetchJson(url).then(function (bundle) {
            return verifyBundle(bundle).then(function (manifest) {
                if (manifest) {
                    expose({ source: "network", build_id: manifest.build_id || "", issued_at: manifest.issued_at || "" });
                    writeCache(name, bundle);
                    return bundle;
                }
                var reason = bundle && bundle.ota ? "bad_signature" : "unsigned";
                return fromCache(name, reason);
            });
        }, function (err) {
            // Réseau : comme avant (le panneau a besoin de l'API), l'erreur s'affiche.
            throw err;
        });
    }

    function fromCache(name, reason) {
        var cached = readCache(name);
        return verifyBundle(cached).then(function (manifest) {
            if (!manifest) throw new Error("Panel update could not be verified (" + reason + "). Please try again later.");
            expose({ source: "cache", reason: reason, build_id: manifest.build_id || "", issued_at: manifest.issued_at || "" });
            return cached;
        });
    }

    window.PGPTOta = Object.freeze({ load: load, verifyManifest: verifyManifest, sha256: sha256 });
})();
