#!/bin/bash
# Tool entry menu: the shell handles selection/collecting parameters; Python handles the actual business commands.
#
# Usage:
#   Local:  ./vastai_manager.sh
#   Remote: bash <(curl -fsSL https://raw.githubusercontent.com/wokiiii2025/Vastai/main/vastai_manager.sh)
#
# Environment variables (set as needed):
#   CIVITAI_API_TOKEN    Civitai API access token (required when downloading models from Civitai)
#   GITHUB_RAW_BASE      Root URL for raw files in the repository (a default is built in; usually no need to set manually)

# ---- Remote bootstrap (refreshes the Python script when run via curl|bash) ----
GITHUB_RAW_BASE="${GITHUB_RAW_BASE:-https://raw.githubusercontent.com/wokiiii2025/Vastai/main}"
SCRIPT_SOURCE="${BASH_SOURCE[0]:-$0}"
IS_REMOTE_BOOTSTRAP=0
if [[ "$SCRIPT_SOURCE" == /dev/fd/* ]] || [[ "$SCRIPT_SOURCE" == bash ]] || [[ "$SCRIPT_SOURCE" == /proc/self/fd/* ]]; then
    IS_REMOTE_BOOTSTRAP=1
fi

resolve_script_dir() {
    if [[ "$IS_REMOTE_BOOTSTRAP" == "1" ]]; then
        echo "/tmp/vastai-manager"
        return
    fi
    cd "$(dirname "$SCRIPT_SOURCE")" 2>/dev/null && pwd || echo "/tmp/vastai-manager"
}

SCRIPT_DIR="$(resolve_script_dir)"
PYTHON_SCRIPT="$SCRIPT_DIR/vastai_manager.py"

if [[ "$IS_REMOTE_BOOTSTRAP" == "1" || ! -f "$PYTHON_SCRIPT" ]]; then
    echo "[Bootstrap] Refreshing the management script..."
    mkdir -p "$SCRIPT_DIR"
    PYTHON_SCRIPT_TMP="$PYTHON_SCRIPT.download"
    curl -fsSL "$GITHUB_RAW_BASE/vastai_manager.py" -o "$PYTHON_SCRIPT_TMP" || {
        rm -f "$PYTHON_SCRIPT_TMP"
        echo "[Error] Failed to download the Python script."
        echo "  Current raw URL: $GITHUB_RAW_BASE/vastai_manager.py"
        echo "  Please check your network connection, or set the GITHUB_RAW_BASE environment variable manually and try again."
        echo "  You can also clone the repository manually and run it locally: git clone https://github.com/wokiiii2025/Vastai.git && cd Vastai && ./vastai_manager.sh"
        exit 1
    }
    mv "$PYTHON_SCRIPT_TMP" "$PYTHON_SCRIPT"
    chmod +x "$PYTHON_SCRIPT" 2>/dev/null || true
    echo "[Bootstrap] Script ready: $PYTHON_SCRIPT"
fi

while true; do
    if [[ -t 1 && -n "$TERM" ]]; then
        clear
    fi
    cat <<'EOF'
 __     __        _      _    _
 \ \   / /_ _ ___| |_   / \  (_)
  \ \ / / _` / __| __| / _ \ | |
   \ V / (_| \__ \ |_ / ___ \| |
    \_/ \__,_|___/\__/_/   \_\_|
EOF
    echo
    echo "  1. Ollama service and model management"
    echo "  2. Vast.ai ComfyUI local check (key directories/files/versions/startup chain)"
    echo "  3. Vast.ai ComfyUI local upgrade (check → backup → upgrade → patch → restart the original way → verify)"
    echo "  4. Download ComfyUI Qwen-Rapid-AIO models (automatically skips existing ones)"
    echo "  5. Download ComfyUI Z-Image-Turbo models (diffusion/LoRA optional, others default)"
    echo "  6. One-click install of ComfyUI custom extensions"
    echo "  7. Download all models for the Wan 2.2 I2V workflow"
    echo "  0. Exit"
    echo
    read -r -p "Select an option [0-7]: " choice

    case "$choice" in
        1)
            python3 "$PYTHON_SCRIPT" ollama-menu
            ;;
        2|3)
            if [[ "$choice" == "2" ]]; then
                python3 "$PYTHON_SCRIPT" vast-comfyui-check
            else
                python3 "$PYTHON_SCRIPT" vast-comfyui-upgrade
            fi

            read -r -p "Press Enter to return to the menu..."
            ;;
        4)
            python3 "$PYTHON_SCRIPT" download-qwen-rapid-model
            read -r -p "Press Enter to return to the menu..."
            ;;
        5)
            python3 "$PYTHON_SCRIPT" download-zimage-turbo-models
            read -r -p "Press Enter to return to the menu..."
            ;;
        6)
            python3 "$PYTHON_SCRIPT" install-comfyui-custom-nodes
            read -r -p "Press Enter to return to the menu..."
            ;;
        7)
            python3 "$PYTHON_SCRIPT" download-wan22-i2v-fl-models
            read -r -p "Press Enter to return to the menu..."
            ;;
        0)
            exit 0
            ;;
        *)
            echo "Invalid option."
            sleep 1
            ;;
    esac
done
