#!/bin/bash
# Avant de poser DavinciClaude.app : fermer celle qui tourne, puis repartir d'un dossier propre.
APP="/Applications/DavinciClaude.app"
pkill -f "^$APP/Contents/MacOS/DavinciClaude" && sleep 2
rm -rf "$APP"
exit 0
