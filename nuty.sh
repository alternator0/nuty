#!/usr/bin/env bash
set -euo pipefail

# Nuty — prosty instalator i launcher dla systemu Linux
# Użycie:
#   ./nuty.sh              (pierwsze uruchomienie instaluje środowisko i odpala GUI)
#   ./nuty.sh --reinstall  (odtwarza środowisko .venv od zera)

APP_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
VENV_DIR="${APP_DIR}/.venv"
VENV_PYTHON="${VENV_DIR}/bin/python"
REINSTALL=0

if [[ "${1:-}" == "--reinstall" ]]; then
    REINSTALL=1
    shift
fi

find_uv() {
    if command -v uv >/dev/null 2>&1; then
        command -v uv
    elif [[ -x "${HOME}/.local/bin/uv" ]]; then
        echo "${HOME}/.local/bin/uv"
    elif [[ -x "${HOME}/.cargo/bin/uv" ]]; then
        echo "${HOME}/.cargo/bin/uv"
    elif [[ -x "${APP_DIR}/bin/uv" ]]; then
        echo "${APP_DIR}/bin/uv"
    else
        return 1
    fi
}

install_env() {
    echo "============================================="
    echo "   Instalator Nuty (Linux)"
    echo "============================================="

    local UV_BIN=""
    if ! UV_BIN="$(find_uv)"; then
        echo "[1/4] Pobieranie lekkiego menedżera pakietów uv..."
        if command -v curl >/dev/null 2>&1; then
            curl -LsSf https://astral.sh/uv/install.sh | sh
        elif command -v wget >/dev/null 2>&1; then
            wget -qO- https://astral.sh/uv/install.sh | sh
        else
            echo "Błąd: potrzebny jest 'curl' lub 'wget', aby pobrać uv." >&2
            exit 1
        fi
        UV_BIN="$(find_uv)"
    else
        echo "[1/4] Znaleziono uv: ${UV_BIN}"
    fi

    echo "[2/4] Tworzenie środowiska Python 3.11 (.venv)..."
    "${UV_BIN}" venv "${VENV_DIR}" --python 3.11 --clear

    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        local GPU_NAME CUDA_VER CUDA_MAJOR CUDA_MINOR TORCH_TAG
        GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1)"
        CUDA_VER="$(nvidia-smi 2>/dev/null | sed -n 's/.*CUDA Version: \([0-9]*\.[0-9]*\).*/\1/p' | head -n 1)"
        CUDA_MAJOR="${CUDA_VER%%.*}"
        CUDA_MINOR="${CUDA_VER#*.}"
        CUDA_MAJOR="${CUDA_MAJOR:-0}"
        CUDA_MINOR="${CUDA_MINOR:-0}"

        if (( CUDA_MAJOR > 12 || (CUDA_MAJOR == 12 && CUDA_MINOR >= 4) )); then
            TORCH_TAG="cu124"
        elif (( CUDA_MAJOR > 11 || (CUDA_MAJOR == 11 && CUDA_MINOR >= 8) )); then
            TORCH_TAG="cu118"
        else
            TORCH_TAG="cpu"
        fi

        if [[ "${TORCH_TAG}" != "cpu" ]]; then
            echo "[3/4] Wykryto GPU NVIDIA (${GPU_NAME}, sterownik CUDA ${CUDA_VER}) — instalacja PyTorch ${TORCH_TAG}..."
            "${UV_BIN}" pip install --no-cache --python "${VENV_PYTHON}" \
                --index-url "https://download.pytorch.org/whl/${TORCH_TAG}" \
                "torch==2.6.0+${TORCH_TAG}" "torchaudio==2.6.0+${TORCH_TAG}"
        else
            echo "[3/4] Wykryto GPU (${GPU_NAME}), ale sterownik CUDA (${CUDA_VER:-nieznany}) jest za stary (<11.8) — instalacja PyTorch CPU..."
            "${UV_BIN}" pip install --no-cache --python "${VENV_PYTHON}" \
                --index-url "https://download.pytorch.org/whl/cpu" \
                "torch==2.6.0+cpu" "torchaudio==2.6.0+cpu"
        fi
    else
        echo "[3/4] Brak karty NVIDIA — instalacja lekkiej wersji PyTorch CPU..."
        "${UV_BIN}" pip install --no-cache --python "${VENV_PYTHON}" \
            --index-url "https://download.pytorch.org/whl/cpu" \
            "torch==2.6.0+cpu" "torchaudio==2.6.0+cpu"
    fi

    echo "[4/4] Instalacja zależności AI (bez potrzeby kompilatora C/C++)..."
    "${UV_BIN}" pip install --no-cache --no-upgrade --python "${VENV_PYTHON}" \
        "setuptools<81" customtkinter audio-separator torchfcpe torchlibrosa onnxruntime \
        moduleconf soxr scipy matplotlib tqdm music21 pretty-midi mido \
        librosa soundfile pydub resampy mir-eval rich yt-dlp \
        huggingface-hub transformers pytorch-lightning pandas einops safetensors httpx rotary-embedding-torch

    # Instalacja z --no-deps pomija zbędne pakiety treningowe wymagające kompilacji C++ (np. ncls)
    "${UV_BIN}" pip install --no-cache --no-deps --python "${VENV_PYTHON}" \
        "transkun>=2.0.1" basic-pitch muscriptor beat-this \
        "https://github.com/haveyouwantto/piano-hand-assignment/archive/refs/heads/main.zip" \
        "https://github.com/xavriley/piano_transcription_inference/archive/refs/heads/master.zip" \
        "https://github.com/xavriley/hf_midi_transcription/archive/refs/heads/main.zip" \
        "https://github.com/xavriley/ADTOF-pytorch/archive/refs/heads/main.zip"

    echo
    echo "Instalacja zakończona pomyślnie!"
    if ! command -v ffmpeg >/dev/null 2>&1; then
        echo "Uwaga: nie znaleziono 'ffmpeg' (zalecane np.: sudo apt install ffmpeg)."
    fi
    if ! command -v mscore >/dev/null 2>&1 && ! command -v mscore3 >/dev/null 2>&1 && ! command -v mscore4 >/dev/null 2>&1 && ! command -v musescore >/dev/null 2>&1; then
        echo "Uwaga: nie znaleziono MuseScore (do generowania PDF zainstaluj: https://musescore.org/pl/download)."
    fi
    echo
}

if [[ "${REINSTALL}" -eq 1 || ! -x "${VENV_PYTHON}" ]]; then
    install_env
fi

cd "${APP_DIR}"
exec "${VENV_PYTHON}" -m app.main "$@"
