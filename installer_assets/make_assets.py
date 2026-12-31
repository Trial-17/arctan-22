"""Génère les visuels des installeurs (Windows Inno Setup + macOS productbuild).

Usage : python3 installer_assets/make_assets.py [marque]   (sans marque : toutes)
Sorties : installer_assets/<marque>/ (BMP assistant, ICO, fond Mac en TIFF Retina),
          installer_assets/davinci/app.icns (icône de l'application Mac).
Les fichiers générés sont commités : le CI ne relance pas ce script.
"""
import math
import os
import subprocess
import sys
from PIL import Image, ImageDraw, ImageFont

ROOT = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(ROOT)
LOGO = os.path.join(ROOT, "logo.png")
# Geist (variable), la police du site premierecopilot.com
GEIST = os.path.join(ROOT, "fonts/Geist.woff2")

# Fond uni du thème sombre du site (--color-bg), sans dégradé
BG = (10, 10, 10)
FG_SOFT = (163, 163, 163)  # --color-fg-soft

BRANDS = {
    "premiere": {"name": "PremiereCopilot", "tagline": ["AI Copilot for", "Adobe Premiere Pro"]},
    "davinci": {"name": "DavinciClaude", "tagline": ["Claude, native inside", "DaVinci Resolve"]},
    "aftereffects": {"name": "AEclaude", "tagline": ["Claude, native inside", "After Effects"]},
}


def font(weight, size):
    f = ImageFont.truetype(GEIST, size)
    f.set_variation_by_name(weight)
    return f


def paste_logo(im, size, cx, cy):
    logo = Image.open(LOGO).convert("RGBA").resize((size, size), Image.LANCZOS)
    im.paste(logo, (int(cx - size / 2), int(cy - size / 2)), logo)


def wizard_image(brand, scale):
    """Panneau gauche de l'assistant Windows (164x314 à 100 %)."""
    w, h = round(164 * scale), round(314 * scale)
    im = Image.new("RGB", (w, h), BG)
    paste_logo(im, round(76 * scale), w / 2, h * 0.36)
    d = ImageDraw.Draw(im)
    f_name = font(b"SemiBold", round(15.5 * scale))
    f_tag = font(b"Regular", round(10.5 * scale))
    y = h * 0.58
    d.text((w / 2, y), brand["name"], font=f_name, fill=(250, 250, 250), anchor="mm")
    y += 22 * scale
    for line in brand["tagline"]:
        d.text((w / 2, y), line, font=f_tag, fill=FG_SOFT, anchor="mm")
        y += 14 * scale
    return im


def small_image(scale):
    """Vignette en haut à droite des pages intérieures (55x55 à 100 %)."""
    s = round(55 * scale)
    im = Image.new("RGB", (s, s), (255, 255, 255))
    paste_logo(im, s, s / 2, s / 2)
    return im


def mac_background(scale):
    """Fond de l'installeur macOS : logo en bas à gauche, sous la liste des étapes."""
    w, h = round(180 * scale), round(150 * scale)
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    logo = Image.open(LOGO).convert("RGBA").resize((round(72 * scale),) * 2, Image.LANCZOS)
    im.paste(logo, (round(26 * scale), h - round(98 * scale)), logo)
    return im


def app_icon(size):
    """Icône de l'application Mac : le logo redessiné, logo.png s'arrêtant à 256 px.
    Forme et marges de la grille d'Apple (carré de 824 sur 1024), même dessin au centre."""
    k = 4  # dessiné quatre fois plus grand puis réduit : bords nets
    s = size * k
    im = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    edge, green = s * 100 / 1024, (30, 253, 161)
    d.rounded_rectangle((edge, edge, s - edge, s - edge), radius=s * 186 / 1024, fill=green)
    unit = (s - 2 * edge) / 240  # une unité = un pixel du logo de 256
    at = lambda x, y: (s / 2 + x * unit, s / 2 + y * unit)

    def frame(angle, sides):
        """Côtés d'un carré blanc de 104 (trait de 4), tourné de `angle` degrés."""
        c, n = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        ring = [[at((x * c - y * n) * h, (x * n + y * c) * h) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))] for h in (54, 50)]
        for i in sides:
            j = (i + 1) % 4
            d.polygon([ring[0][i], ring[0][j], ring[1][j], ring[1][i]], fill="white")

    # Deux côtés passent derrière le carré noir, les six autres devant.
    frame(30, [0])
    frame(-30, [3])
    d.rectangle((*at(-52, -52), *at(52, 52)), fill="black")
    d.rectangle((*at(-30, -30), *at(30, 30)), fill=green)
    frame(30, [1, 2, 3])
    frame(-30, [0, 1, 2])
    return im.resize((size, size), Image.LANCZOS)


def main():
    keys = sys.argv[1:] or list(BRANDS)
    if "davinci" in keys:
        app_icon(1024).save(os.path.join(ROOT, "davinci", "app.icns"))
    for key in keys:
        brand = BRANDS[key]
        out = os.path.join(ROOT, key)
        os.makedirs(out, exist_ok=True)
        for scale, suffix in ((1, "100"), (1.5, "150"), (2, "200")):
            wizard_image(brand, scale).save(os.path.join(out, f"wizard_{suffix}.bmp"))
            small_image(scale).save(os.path.join(out, f"wizard_small_{suffix}.bmp"))
        Image.open(LOGO).convert("RGBA").save(
            os.path.join(out, "setup.ico"),
            sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)],
        )
        one, two = os.path.join(out, "bg.png"), os.path.join(out, "bg@2x.png")
        mac_background(1).save(one)
        mac_background(2).save(two)
        subprocess.run(
            ["tiffutil", "-cathidpicheck", one, two, "-out", os.path.join(out, "background.tiff")],
            check=True, capture_output=True,
        )
        os.remove(one)
        os.remove(two)
        wizard_image(brand, 2).save(os.path.join(out, "preview_wizard.png"))


if __name__ == "__main__":
    main()
