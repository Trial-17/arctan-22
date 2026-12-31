#!/bin/bash
# Fabrique build/AEclaude-Installer-Mac.pkg, un seul pkg pour Apple Silicon et Intel (aucun code natif).
#   ./build_aeclaude_mac.sh <version> [identité « Developer ID Installer »]   (sans identité : pkg non signé, pour un essai)
set -euo pipefail
cd "$(dirname "$0")"
VERSION="$1" IDENTITY="${2:-}" OUT="build" WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$OUT" "$WORK/root" "$WORK/scripts" "$WORK/packages"

# Signature de l'extension : sans elle, After Effects refuse d'ouvrir le panneau. Certificat propre à la fabrication.
PASS="$(uuidgen)"
chmod +x frontend/ZXPSignCmd
frontend/ZXPSignCmd -selfSignedCert FR France AEclaude AEclaude "$PASS" "$WORK/cert.p12" -validityDays 3650
frontend/ZXPSignCmd -sign frontend/AEclaude "$WORK/AEclaude.zxp" "$WORK/cert.p12" "$PASS"
frontend/ZXPSignCmd -verify "$WORK/AEclaude.zxp" -certinfo
unzip -q "$WORK/AEclaude.zxp" -d "$WORK/root/AEclaude"

install -m 755 preinstall_aeclaude.sh "$WORK/scripts/preinstall"
pkgbuild --root "$WORK/root" --install-location "/Library/Application Support/Adobe/CEP/extensions" --scripts "$WORK/scripts" \
         --identifier com.trial17.aeclaude --version "$VERSION" "$WORK/packages/component.pkg"

# Pages d'accueil et de fin, fond, 8 langues.
sed "s/__VERSION__/$VERSION/" installer_assets/aftereffects/mac/distribution.xml > "$WORK/distribution.xml"
productbuild --distribution "$WORK/distribution.xml" --resources installer_assets/aftereffects/mac --package-path "$WORK/packages" \
             ${IDENTITY:+--sign "$IDENTITY"} "$OUT/AEclaude-Installer-Mac.pkg"
