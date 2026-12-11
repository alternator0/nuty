#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
ROOT_DIR="$(cd -- "${SCRIPT_DIR}/.." && pwd -P)"

if ! command -v makensis >/dev/null 2>&1; then
    echo "Brak 'makensis' (NSIS). Zainstaluj na Debianie/Ubuntu:" >&2
    echo "  sudo apt update && sudo apt install -y nsis" >&2
    exit 1
fi

mkdir -p "${ROOT_DIR}/dist"
echo "1/2 Kompilowanie natywnego launchera Nuty.exe..."
makensis "${SCRIPT_DIR}/NutyLauncher.nsi"
echo "2/2 Kompilowanie instalatora NutySetup.exe..."
makensis "${SCRIPT_DIR}/NutySetup.nsi"
echo ""
echo "Gotowe! Instalator Windows: ${ROOT_DIR}/dist/NutySetup.exe"
