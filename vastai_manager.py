#!/usr/bin/env python3
import os
import sys
import subprocess
import time
import argparse
import shutil
import urllib.request
import urllib.parse
import json
import re
import tempfile
from pathlib import Path

# ==========================================
# Default configuration
# ==========================================
WORK_DIR = "/workspace/ollama"
LOG_DIR = os.path.join(WORK_DIR, "logs")
MODELS_DIR = os.path.join(WORK_DIR, "models")
GGUF_DIR = os.path.join(MODELS_DIR, "gguf")
CONFIG_FILE = os.path.join(WORK_DIR, "manager_config.json")
OLLAMA_SUGGESTED_PORT = "40056"

# Model configuration
MODEL_URL = "https://huggingface.co/mradermacher/Huihui-Qwen3-4B-Instruct-2507-abliterated-GGUF/resolve/main/Huihui-Qwen3-4B-Instruct-2507-abliterated.Q8_0.gguf"
MODEL_NAME = "huihui-qwen3-4b:latest"
GGUF_FILENAME = "Huihui-Qwen3-4B-Instruct-2507-abliterated.Q8_0.gguf"

# ComfyUI Z-Image model download configuration
COMFYUI_MODELS_ROOT = "/workspace/ComfyUI/models"
ZIMAGE_MODELS = [
    {
        "subdir": "text_encoders",
        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
    },
    {
        "subdir": "diffusion_models",
        "url": "https://civitai.red/api/download/models/2543657?fileId=2432032",
        "token_env": "CIVITAI_API_TOKEN",
        "token_query_param": "token",
        "filename_from_response": True,
    },
    {
        "subdir": "diffusion_models",
        "url": "https://civitai.red/api/download/models/2903129?fileId=2781142",
        "token_env": "CIVITAI_API_TOKEN",
        "token_query_param": "token",
        "filename_from_response": True,
    },
    {
        "subdir": "vae",
        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
    },
]
ZIMAGE_OBSOLETE_MODELS = [
    os.path.join(COMFYUI_MODELS_ROOT, "model_patches", "Z-Image-Turbo-Fun-Controlnet-Union.safetensors"),
]

# Z-Image-Turbo model download configuration (HuggingFace only, no Civitai token involved)
ZIMAGE_TURBO_TEXT_ENCODER_MODEL = {
    "subdir": "text_encoders",
    "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/text_encoders/qwen_3_4b.safetensors",
}
ZIMAGE_TURBO_VAE_MODEL = {
    "subdir": "vae",
    "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/vae/ae.safetensors",
}
ZIMAGE_TURBO_OFFICIAL_DIFFUSION_MODELS = [
    {
        "key": "official",
        "name": "Official Z-Image-Turbo BF16",
        "subdir": "diffusion_models",
        "url": "https://huggingface.co/Comfy-Org/z_image_turbo/resolve/main/split_files/diffusion_models/z_image_turbo_bf16.safetensors",
    },
    {
        "key": "z-anime",
        "name": "Z-Anime Distill 8step BF16",
        "subdir": "diffusion_models",
        "url": "https://huggingface.co/SeeSee21/Z-Anime/resolve/main/diffusion_models/z-anime-distill-8step-bf16.safetensors",
    },
]
ZIMAGE_TURBO_OTHER_DIFFUSION_MODELS = [
    {
        "key": "2602-nsfw",
        "name": "2602 NSFW ZIT BSY BF16",
        "subdir": "diffusion_models",
        "url": "https://huggingface.co/wiikoo/checkpoint/resolve/main/tongyi/2602_NSFW_ZIT_BSY_bf16.safetensors",
    },
]
ZIMAGE_TURBO_LORA_MODEL_OPTIONS = [
    {
        "key": "none",
        "name": "Do not download LoRA",
        "subdir": None,
        "url": None,
    },
    {
        "key": "zpenis-v9",
        "name": "zpenis v9 erect limited",
        "subdir": "loras",
        "url": "https://huggingface.co/wiikoo/checkpoint/resolve/main/tongyi/zpenis_v9_erect_limited_000033300.safetensors",
    },
]
ZIMAGE_TURBO_MODELS = [
    ZIMAGE_TURBO_TEXT_ENCODER_MODEL,
    *ZIMAGE_TURBO_OFFICIAL_DIFFUSION_MODELS,
    ZIMAGE_TURBO_VAE_MODEL,
]

# Qwen-Rapid-AIO model download configuration
QWEN_RAPID_AIO_MODEL = {
    "subdir": "checkpoints",
    "url": "https://huggingface.co/Phr00t/Qwen-Image-Edit-Rapid-AIO/resolve/main/v17/Qwen-Rapid-AIO-NSFW-v17.safetensors",
}

# Wan 2.2 I2V models required by the video-i2v-fl-api-2.json workflow
WAN22_I2V_FL_MODELS = [
    {
        "subdir": "clip_vision",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/clip_vision/clip_vision_h.safetensors",
    },
    {
        "subdir": "vae",
        "url": "https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/resolve/main/split_files/vae/wan_2.1_vae.safetensors",
    },
    {
        "subdir": "text_encoders",
        "url": "https://huggingface.co/NSFW-API/NSFW-Wan-UMT5-XXL/resolve/main/nsfw_wan_umt5-xxl_fp8_scaled.safetensors",
    },
    {
        "subdir": "diffusion_models/GGUF",
        "url": "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/HighNoise/Wan2.2-I2V-A14B-HighNoise-Q5_K_M.gguf",
    },
    {
        "subdir": "diffusion_models/GGUF",
        "url": "https://huggingface.co/QuantStack/Wan2.2-I2V-A14B-GGUF/resolve/main/LowNoise/Wan2.2-I2V-A14B-LowNoise-Q5_K_M.gguf",
    },
    {
        "subdir": "loras/lightx2v",
        "url": "https://huggingface.co/Kutches/UncensoredV2/resolve/main/lightx2v_I2V_14B_480p_cfg_step_distill_rank128_bf16.safetensors",
    },
    {
        "subdir": "loras/WAN2.2",
        "url": "https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA/resolve/main/NSFW-22-H-e8.safetensors",
    },
    {
        "subdir": "loras/WAN2.2",
        "url": "https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA/resolve/main/NSFW-22-L-e8.safetensors",
    },
    {
        "subdir": "loras/Video Loras/wan 2.2",
        "url": "https://huggingface.co/adbrasi/wanlotest/resolve/main/pworship_high_noise.safetensors",
    },
    {
        "subdir": "loras/Video Loras/wan 2.2",
        "url": "https://huggingface.co/adbrasi/wanlotest/resolve/main/pworship_low_noise.safetensors",
    },
]

# ComfyUI custom extensions (duplicate repositories in the user's list have been removed)
COMFYUI_CUSTOM_NODES_DIR = "/workspace/ComfyUI/custom_nodes"
COMFYUI_CUSTOM_NODE_REPOS = [
    "https://github.com/ltdrdata/ComfyUI-Manager.git",
    "https://github.com/Fannovel16/comfyui_controlnet_aux.git",
    "https://github.com/Lightricks/ComfyUI-LTXVideo.git",
    "https://github.com/kijai/ComfyUI-KJNodes.git",
    "https://github.com/rgthree/rgthree-comfy.git",
    "https://github.com/yolain/ComfyUI-Easy-Use.git",
    "https://github.com/Kosinkadink/ComfyUI-VideoHelperSuite.git",
    "https://github.com/pythongosssss/ComfyUI-Custom-Scripts.git",
    "https://github.com/cubiq/ComfyUI_essentials.git",
    "https://github.com/aria1th/ComfyUI-LogicUtils.git",
    "https://github.com/Mattabyte/ComfyUI-LTXVideo-Registry_Mattabyte.git",
    "https://github.com/SethRobinson/comfyui-workflow-to-api-converter-endpoint.git",
    "https://github.com/chflame163/ComfyUI_LayerStyle.git",
    "https://github.com/1038lab/ComfyUI-RMBG.git",
    "https://github.com/wallen0322/ComfyUI-Wan22FMLF.git",
    "https://github.com/bollerdominik/ComfyUI-load-lora-from-url.git",
    "https://github.com/calcuis/gguf.git",
    "https://github.com/lihaoyun6/ComfyUI-Segformer_Ultra_Fast.git",
    "https://github.com/city96/ComfyUI-GGUF.git",
    "https://github.com/walke2019/ComfyUI-GGUF-VLM.git",
    "https://github.com/weekii/comfyui-save-image-pro.git",
]

# ==========================================
# Visual styling utilities
# ==========================================
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    NC = '\033[0m'
    BOLD = '\033[1m'
    CYAN = '\033[96m'

def print_banner():
    if sys.stdout.isatty() and os.environ.get("TERM"):
        os.system('clear')
    print(f"{Colors.CYAN}{Colors.BOLD}")
    print(r""" __     __        _      _    _
 \ \   / /_ _ ___| |_   / \  (_)
  \ \ / / _` / __| __| / _ \ | |
   \ V / (_| \__ \ |_ / ___ \| |
    \_/ \__,_|___/\__/_/   \_\_|""")
    print(f"{Colors.NC}")

def print_info(msg): print(f"{Colors.BLUE}[INFO]{Colors.NC} {msg}")
def print_success(msg): print(f"{Colors.GREEN}[SUCCESS]{Colors.NC} {msg}")
def print_warning(msg): print(f"{Colors.YELLOW}[WARNING]{Colors.NC} {msg}")
def print_error(msg): print(f"{Colors.RED}[ERROR]{Colors.NC} {msg}")

# ==========================================
# Vast.ai ComfyUI local / optional SSH upgrade tools
# ==========================================
VAST_DEFAULT_USER = "root"
VAST_DEFAULT_KEY = os.path.expanduser("~/.ssh/id_rsa")
VAST_COMFY_DIR = "/workspace/ComfyUI"
VAST_VENV_ACTIVATE = "/venv/main/bin/activate"
VAST_STARTUP_FILES = [
    "/opt/supervisor-scripts/comfyui.sh",
    "/workspace/comfyui_gpus_start.sh",
]

def ensure_private_key_permissions(key_path):
    path = Path(key_path).expanduser()
    if not path.exists():
        print_error(f"SSH private key does not exist: {path}")
        return False

    mode = path.stat().st_mode & 0o777
    if mode & 0o077:
        print_warning(f"SSH private key permissions are too open ({oct(mode)}); automatically changing to 600.")
        path.chmod(0o600)
    return True

def ssh_base_cmd(host, port, key_path, user=VAST_DEFAULT_USER):
    return [
        "ssh",
        "-i", str(Path(key_path).expanduser()),
        "-p", str(port),
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", "ConnectTimeout=10",
        f"{user}@{host}",
    ]

def ssh_run(host, port, key_path, remote_cmd, user=VAST_DEFAULT_USER, stream=True, check=True):
    cmd = ssh_base_cmd(host, port, key_path, user) + [remote_cmd]
    if stream:
        proc = subprocess.run(cmd, text=True)
    else:
        proc = subprocess.run(cmd, text=True, capture_output=True)

    if check and proc.returncode != 0:
        if not stream and proc.stderr:
            print_error(proc.stderr.strip())
        raise RuntimeError(f"SSH command failed with exit code: {proc.returncode}")
    return proc.stdout.strip() if not stream and proc.stdout else ""

def local_run(script, check=True):
    proc = subprocess.run(["bash", "-lc", script], text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Local command failed with exit code: {proc.returncode}")
    return proc.returncode == 0

def run_vast_script(script, host=None, port=None, key_path=None, user=VAST_DEFAULT_USER):
    if host and port:
        return ssh_run(host, port, key_path or VAST_DEFAULT_KEY, script, user=user, stream=True)
    return local_run(script)

def print_vast_target(host=None, port=None, key_path=None):
    if host and port:
        print_info(f"Execution mode: remote SSH root@{host}:{port}")
        print_info(f"SSH private key: {Path(key_path or VAST_DEFAULT_KEY).expanduser()}")
    else:
        print_info("Execution mode: local Vast.ai server")
        print_info("No SSH connection will be created; please run this script directly on the target server.")

def vast_preflight_script():
    return r'''
set -e
get_supervisor_port() {
  grep -E 'COMFYUI_ARGS=.*--port[ =]?[0-9]+' /opt/supervisor-scripts/comfyui.sh 2>/dev/null \
    | sed -E 's/.*--port[ =]?([0-9]+).*/\1/' \
    | tail -1
}
get_gpu_base_port() {
  grep -E '^BASE_PORT=' /workspace/comfyui_gpus_start.sh 2>/dev/null \
    | sed -E 's/.*BASE_PORT=([0-9]+).*/\1/' \
    | tail -1
}
get_gpu_count() {
  nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | wc -l
}
print_expected_ports() {
  supervisor_port=$(get_supervisor_port)
  base_port=$(get_gpu_base_port)
  gpu_count=$(get_gpu_count)
  printf "supervisor_port=%s\n" "${supervisor_port:-unknown}"
  printf "gpu_base_port=%s\n" "${base_port:-unknown}"
  printf "gpu_count=%s\n" "${gpu_count:-0}"
  if [ -n "${base_port:-}" ] && [ "${gpu_count:-0}" -gt 0 ]; then
    printf "gpu_ports="
    i=0
    while [ "$i" -lt "$gpu_count" ]; do
      printf "%s " "$((base_port + i))"
      i=$((i + 1))
    done
    printf "\n"
  fi
}
list_expected_ports() {
  supervisor_port=$(get_supervisor_port)
  base_port=$(get_gpu_base_port)
  gpu_count=$(get_gpu_count)
  [ -n "${supervisor_port:-}" ] && echo "$supervisor_port"
  if [ -n "${base_port:-}" ] && [ "${gpu_count:-0}" -gt 0 ]; then
    i=0
    while [ "$i" -lt "$gpu_count" ]; do
      echo "$((base_port + i))"
      i=$((i + 1))
    done
  fi
}
kill_expected_gpu_listeners() {
  base_port=$(get_gpu_base_port)
  gpu_count=$(get_gpu_count)
  if [ -z "${base_port:-}" ] || [ "${gpu_count:-0}" -le 0 ]; then
    echo "No GPU ports derived from startup script/GPU count."
    return 0
  fi
  i=0
  while [ "$i" -lt "$gpu_count" ]; do
    port=$((base_port + i))
    pid=$(ss -tlnp | grep ":${port} " | sed -E "s/.*pid=([0-9]+).*/\1/" | head -1 || true)
    if [ -n "${pid:-}" ]; then
      echo "port $port pid $pid"
      kill "$pid" || true
    else
      echo "port $port no listener"
    fi
    i=$((i + 1))
  done
}
print_expected_port_listeners() {
  for port in $(list_expected_ports); do
    ss -tlnp | grep ":${port} " || true
  done
}
missing=0
require_path() {
  if [ ! -e "$1" ]; then
    echo "MISSING path: $1"
    missing=1
  else
    echo "OK path: $1"
  fi
}
require_cmd() {
  if ! command -v "$1" >/dev/null 2>&1; then
    echo "MISSING command: $1"
    missing=1
  else
    echo "OK command: $1 -> $(command -v "$1")"
  fi
}

printf "\n== Required paths ==\n"
require_path /workspace
require_path /workspace/ComfyUI
require_path /workspace/ComfyUI/.git
require_path /workspace/ComfyUI/main.py
require_path /workspace/ComfyUI/requirements.txt
require_path /venv/main/bin/activate
require_path /venv/main/bin/python
require_path /opt/supervisor-scripts/comfyui.sh
require_path /workspace/comfyui_gpus_start.sh

printf "\n== Required commands ==\n"
require_cmd git
require_cmd python3
require_cmd curl
require_cmd ss
require_cmd supervisorctl
require_cmd uv

if [ "$missing" -ne 0 ]; then
  echo "Preflight failed: required Vast.ai/ComfyUI paths or commands are missing."
  exit 20
fi

printf "\n== Startup file hashes (must remain unchanged) ==\n"
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh

printf "\n== Ports derived from existing startup files ==\n"
print_expected_ports
'''

def vast_comfyui_check(host=None, port=None, key_path=None, user=VAST_DEFAULT_USER):
    print_banner()
    print_info("Vast.ai ComfyUI check")
    print_vast_target(host, port, key_path)

    if host and port and not ensure_private_key_permissions(key_path or VAST_DEFAULT_KEY):
        return False

    check_script = vast_preflight_script() + r'''
set -e
printf "\n== Host ==\n"
hostname
whoami
pwd

printf "\n== Workspace ==\n"
ls -la /workspace 2>/dev/null || true

printf "\n== ComfyUI paths ==\n"
ls -ld /workspace/ComfyUI /opt/workspace-internal/ComfyUI 2>/dev/null || true
realpath /workspace/ComfyUI /opt/workspace-internal/ComfyUI 2>/dev/null || true

printf "\n== Git status ==\n"
cd /workspace/ComfyUI
git rev-parse --is-inside-work-tree
git remote -v
printf "current_head="
git rev-parse --short HEAD
printf "branch="
git branch --show-current || true
git status --short
git fetch --prune origin master
printf "origin_master="
git rev-parse --short origin/master
printf "ahead_behind="
git rev-list --left-right --count HEAD...origin/master

printf "\n== Python packages ==\n"
. /venv/main/bin/activate
python --version
uv --version 2>/dev/null || true
python -m pip show comfyui-frontend-package comfyui-workflow-templates comfyui-embedded-docs torch 2>/dev/null | awk '/^(Name|Version):/ {print}'

printf "\n== Startup scripts (read-only) ==\n"
printf "Note: the following is print-only; the Vast.ai startup files and startup arguments are not modified.\n"
sed -n '1,220p' /opt/supervisor-scripts/comfyui.sh 2>/dev/null || true
printf "\n-- /workspace/comfyui_gpus_start.sh --\n"
sed -n '1,220p' /workspace/comfyui_gpus_start.sh 2>/dev/null || true

printf "\n== Processes and ports ==\n"
supervisorctl status comfyui 2>/dev/null || true
ps -eo pid,ppid,cmd | grep -E '[p]ython main.py|[b]ash -c .*main.py' | sed -n '1,120p' || true
print_expected_port_listeners
'''
    run_vast_script(check_script, host=host, port=port, key_path=key_path, user=user)
    return True

def vast_comfyui_upgrade(host=None, port=None, key_path=None, user=VAST_DEFAULT_USER):
    print_banner()
    print_info("Vast.ai ComfyUI upgrade")
    print_vast_target(host, port, key_path)

    if host and port and not ensure_private_key_permissions(key_path or VAST_DEFAULT_KEY):
        return False

    print_info("Running pre-upgrade checks...")
    vast_comfyui_check(host, port, key_path, user=user)

    print_info("Starting ComfyUI upgrade; /opt/supervisor-scripts and /workspace/comfyui_gpus_start.sh will not be modified.")
    upgrade_script = vast_preflight_script() + r'''
set -euo pipefail
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh > /tmp/vast_comfyui_startup_hash_before.txt
cd /workspace/ComfyUI

git fetch --prune origin master
backup_branch="vastai-pre-upgrade-$(date +%Y%m%d-%H%M%S)"
old_head=$(git rev-parse --short HEAD)
new_head=$(git rev-parse --short origin/master)

printf "Creating backup branch %s at %s\n" "$backup_branch" "$old_head"
git branch "$backup_branch" HEAD

git diff --name-only --diff-filter=D > /tmp/comfyui_deleted_paths.txt
if [ -s /tmp/comfyui_deleted_paths.txt ]; then
  printf "Preserving deleted paths:\n"
  sed -n '1,120p' /tmp/comfyui_deleted_paths.txt
  xargs -a /tmp/comfyui_deleted_paths.txt git stash push -m "vastai-upgrade-preserve-deletions-$old_head" --
fi

printf "Stopping Vast supervisor comfyui...\n"
supervisorctl stop comfyui || true

printf "Killing GPU listeners by port...\n"
kill_expected_gpu_listeners
sleep 5

printf "Switching to master and fast-forwarding to origin/master %s...\n" "$new_head"
git switch master
git merge --ff-only origin/master

if [ -s /tmp/comfyui_deleted_paths.txt ]; then
  while IFS= read -r f; do
    [ -n "$f" ] && rm -f -- "$f"
  done < /tmp/comfyui_deleted_paths.txt
  git stash list | grep -q "vastai-upgrade-preserve-deletions-$old_head" && git stash drop stash@{0} || true
fi

printf "Installing requirements in /venv/main with uv...\n"
. /venv/main/bin/activate
uv pip --no-cache-dir install -r requirements.txt

printf "Restarting Vast supervisor comfyui...\n"
supervisorctl start comfyui || supervisorctl restart comfyui || true
sleep 10

printf "Verifying Vast.ai startup files were not modified before GPU start...\n"
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh > /tmp/vast_comfyui_startup_hash_after.txt
if ! cmp -s /tmp/vast_comfyui_startup_hash_before.txt /tmp/vast_comfyui_startup_hash_after.txt; then
  echo "ERROR: Vast.ai startup files changed. Aborting before GPU helper start."
  diff -u /tmp/vast_comfyui_startup_hash_before.txt /tmp/vast_comfyui_startup_hash_after.txt || true
  exit 30
fi

printf "Starting GPU helper script with original startup path...\n"
WORKSPACE=/workspace /workspace/comfyui_gpus_start.sh || true

printf "\nUpgrade summary:\n"
printf "old_head=%s\nnew_head=%s\nbackup_branch=%s\n" "$old_head" "$(git rev-parse --short HEAD)" "$backup_branch"
printf "frontend="; python -m pip show comfyui-frontend-package | awk '/^Version:/ {print $2}'
printf "templates="; python -m pip show comfyui-workflow-templates | awk '/^Version:/ {print $2}'
printf "embedded_docs="; python -m pip show comfyui-embedded-docs | awk '/^Version:/ {print $2}'
printf "status:\n"; git status --short
'''
    run_vast_script(upgrade_script, host=host, port=port, key_path=key_path, user=user)

    print_info("Checking for and fixing the known LTXVideo custom node compatibility issue...")
    patch_script = r'''
set -e
node_dir="/workspace/ComfyUI/custom_nodes/ComfyUI-LTXVideo-Registry_Mattabyte"
file="$node_dir/tricks/modules/ltx_model.py"

if [ -f "$file" ]; then
  cd "$node_dir"
  git fetch --prune origin || true
  printf "LTXVideo node status before patch:\n"
  git status --short || true
  if grep -q "precompute_freqs_cis" "$file"; then
    cp "$file" /tmp/ltx_model.py.vastai-prepatch
    perl -0pi -e 's/,\n\s*precompute_freqs_cis//' "$file"
    perl -0pi -e 's/pe = precompute_freqs_cis\(/pe = self._precompute_freqs_cis(/' "$file"
    printf "Applied LTXVideo compatibility patch if needed.\n"
    git diff -- tricks/modules/ltx_model.py || true
  else
    printf "LTXVideo compatibility patch not needed.\n"
  fi
else
  printf "LTXVideo custom node not present, skipping patch.\n"
fi
'''
    run_vast_script(patch_script, host=host, port=port, key_path=key_path, user=user)

    print_info("Restarting ComfyUI so the custom node patch takes effect...")
    restart_script = r'''
set -e
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh > /tmp/vast_comfyui_startup_hash_before_restart.txt
supervisorctl restart comfyui || true
kill_expected_gpu_listeners
sleep 5
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh > /tmp/vast_comfyui_startup_hash_after_restart.txt
if ! cmp -s /tmp/vast_comfyui_startup_hash_before_restart.txt /tmp/vast_comfyui_startup_hash_after_restart.txt; then
  echo "ERROR: Vast.ai startup files changed during restart."
  diff -u /tmp/vast_comfyui_startup_hash_before_restart.txt /tmp/vast_comfyui_startup_hash_after_restart.txt || true
  exit 31
fi
WORKSPACE=/workspace /workspace/comfyui_gpus_start.sh || true
'''
    run_vast_script(restart_script, host=host, port=port, key_path=key_path, user=user)

    print_info("Running final verification...")
    verify_script = r'''
set -e
expected_version="0.21.1"
cd /workspace/ComfyUI
printf "\n== Versions ==\n"
head_now=$(git rev-parse --short HEAD)
echo "$head_now"
git status --short
. /venv/main/bin/activate
python - <<'PY'
import comfyui_version
print("comfyui_version", getattr(comfyui_version, "__version__", "unknown"))
PY
python -m pip show comfyui-frontend-package comfyui-workflow-templates comfyui-embedded-docs | awk '/^(Name|Version):/ {print}'

printf "\n== Waiting for HTTP checks ==\n"
failed=0
ports=$(list_expected_ports | sort -n | uniq)
if [ -z "$ports" ]; then
  echo "ERROR: Could not derive any ComfyUI ports from existing startup files."
  exit 40
fi
for port in $ports; do
  ok=0
  for i in $(seq 1 24); do
    body=$(curl -fsS --max-time 5 "http://127.0.0.1:${port}/system_stats" 2>/dev/null || true)
    version=$(printf "%s" "$body" | sed -n 's/.*"comfyui_version": "\([^"]*\)".*/\1/p')
    if [ -n "$version" ]; then
      echo "$port comfyui_version=$version"
      ok=1
      break
    fi
    sleep 5
  done
  if [ "$ok" -ne 1 ]; then
    echo "$port FAILED"
    failed=1
  fi
done

printf "\n== Supervisor and ports ==\n"
supervisorctl status comfyui || true
print_expected_port_listeners

printf "\n== Recent log signals ==\n"
tail -n 280 /workspace/comfyui_gpu0.log | grep -Ei 'ComfyUI-LTXVideo-Registry|IMPORT FAILED|precompute_freqs_cis|traceback|cannot import|error|failed' || true
tail -n 380 /var/log/portal/comfyui.log | grep -Ei 'ComfyUI-LTXVideo-Registry|IMPORT FAILED|precompute_freqs_cis|traceback|cannot import|error|failed' || true

if tail -n 280 /workspace/comfyui_gpu0.log | grep -Eq 'IMPORT FAILED.*ComfyUI-LTXVideo-Registry|precompute_freqs_cis'; then
  echo "ERROR: LTXVideo compatibility failure is still present in fresh GPU log."
  failed=1
fi

if [ "$failed" -ne 0 ]; then
  echo "ERROR: Final verification failed."
  exit 40
fi

printf "\n== Startup file hashes after completion ==\n"
sha256sum /opt/supervisor-scripts/comfyui.sh /workspace/comfyui_gpus_start.sh

printf "\n== Backup branches ==\n"
git branch --list 'vastai-pre-upgrade-*' -v || true

printf "\n== Custom node diff ==\n"
git -C custom_nodes/ComfyUI-LTXVideo-Registry_Mattabyte status --short 2>/dev/null || true
git -C custom_nodes/ComfyUI-LTXVideo-Registry_Mattabyte diff -- tricks/modules/ltx_model.py 2>/dev/null || true
'''
    run_vast_script(verify_script, host=host, port=port, key_path=key_path, user=user)
    print_success("Vast.ai ComfyUI upgrade process completed.")
    return True

# ==========================================
# Core logic
# ==========================================
def load_config():
    if os.path.exists(CONFIG_FILE):
        with open(CONFIG_FILE, 'r') as f:
            cfg = json.load(f)
        return {"port": str(cfg.get("port", "") or ""), "host": cfg.get("host", "0.0.0.0") or "0.0.0.0"}
    return {"port": "", "host": "0.0.0.0"}

def save_config(port, host):
    os.makedirs(WORK_DIR, exist_ok=True)
    with open(CONFIG_FILE, 'w') as f: json.dump({"port": str(port), "host": host}, f)

def prompt_for_ollama_port(config=None):
    config = config or load_config()
    current = config.get("port") or ""
    while True:
        if current:
            prompt = f"{Colors.BOLD}Enter the Ollama service port (current: {current}, press Enter to keep): {Colors.NC}"
        else:
            prompt = f"{Colors.BOLD}Enter the Ollama service port (suggested: {OLLAMA_SUGGESTED_PORT}, cannot be empty): {Colors.NC}"
        new_port = input(prompt).strip()
        if not new_port and current:
            new_port = current
        if not new_port:
            print_warning("A port must be entered for the first-time setup; the script will not arbitrarily use a fixed default port.")
            continue
        if not new_port.isdigit():
            print_warning("The port must be a number.")
            continue
        if not (1 <= int(new_port) <= 65535):
            print_warning("The port must be in the range 1-65535.")
            continue
        return new_port

def require_ollama_config():
    config = load_config()
    if config.get("port"):
        return config
    print_warning("The Ollama service port has not been configured yet.")
    if not sys.stdin.isatty():
        raise RuntimeError("In non-interactive mode, please specify the Ollama port via --port first.")
    port = prompt_for_ollama_port(config)
    save_config(port, config["host"])
    print_success(f"Ollama port configured as: {port}")
    return load_config()

def is_root():
    return os.getuid() == 0

def run_cmd(cmd, env=None, capture=False, check=True):
    try:
        e = os.environ.copy()
        if env: e.update(env)
        res = subprocess.run(cmd, shell=True, env=e, check=check, capture_output=capture, text=True)
        return res.stdout.strip() if capture else True
    except: return False

def format_bytes(size):
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.1f} {unit}" if unit != "B" else f"{int(value)} {unit}"
        value /= 1024

def get_zimage_model_specs():
    return ZIMAGE_MODELS

def get_zimage_turbo_diffusion_options(choice=None, other_choice=None):
    normalized = (choice or "").strip().lower().replace("_", "-")
    if normalized in ("", "1", "official", "default", "turbo", "bundle"):
        return [dict(model) for model in ZIMAGE_TURBO_OFFICIAL_DIFFUSION_MODELS]
    if normalized in ("2", "other", "others", "series", "z-image", "zimage"):
        other_normalized = (other_choice or "2602").strip().lower().replace("_", "-")
        if other_normalized in ("", "1", "2602", "2602-nsfw", "nsfw", "tongyi", "bsy"):
            return [dict(ZIMAGE_TURBO_OTHER_DIFFUSION_MODELS[0])]
        return []
    if normalized in ("2602", "2602-nsfw", "nsfw", "tongyi", "bsy"):
        return [dict(ZIMAGE_TURBO_OTHER_DIFFUSION_MODELS[0])]
    return []

def get_zimage_turbo_lora_option(choice=None):
    normalized = (choice or "").strip().lower().replace("_", "-")
    if normalized in ("", "0", "1", "none", "no", "n", "skip"):
        return dict(ZIMAGE_TURBO_LORA_MODEL_OPTIONS[0])
    if normalized in ("2", "yes", "y", "zpenis", "zpenis-v9", "lora"):
        return dict(ZIMAGE_TURBO_LORA_MODEL_OPTIONS[1])
    return None

def choose_zimage_turbo_diffusion_models():
    env_choice = os.environ.get("ZIMAGE_TURBO_DIFFUSION_VARIANT")
    if env_choice:
        other_choice = os.environ.get("ZIMAGE_TURBO_OTHER_VARIANT")
        options = get_zimage_turbo_diffusion_options(env_choice, other_choice)
        if options:
            print_info(
                "Using environment variable ZIMAGE_TURBO_DIFFUSION_VARIANT="
                f"{env_choice}: {', '.join(option['name'] for option in options)}"
            )
            return options
        print_warning(f"Invalid ZIMAGE_TURBO_DIFFUSION_VARIANT={env_choice}; defaulting to the official model bundle.")
        return get_zimage_turbo_diffusion_options("official")

    if not sys.stdin.isatty():
        options = get_zimage_turbo_diffusion_options("official")
        print_info(f"No interactive input detected; defaulting to: {', '.join(option['name'] for option in options)}")
        return options

    print("Select the diffusion_models source:")
    print("  1. Official model bundle (Official Z-Image-Turbo BF16 + Z-Anime Distill 8step BF16)")
    print("  2. Other Z-Image series models")
    choice = input("Select [1-2, default 1]: ").strip()
    normalized = choice.strip().lower().replace("_", "-")
    other_choice = None
    if normalized in ("2", "other", "others", "series", "z-image", "zimage"):
        print("Select an other Z-Image series model:")
        for index, option in enumerate(ZIMAGE_TURBO_OTHER_DIFFUSION_MODELS, start=1):
            print(f"  {index}. {option['name']}")
        other_choice = input("Select [1, default 1]: ").strip()
    options = get_zimage_turbo_diffusion_options(choice, other_choice)
    if not options:
        print_warning("Invalid selection; defaulting to the official model bundle.")
        options = get_zimage_turbo_diffusion_options("official")
    print_info(f"Selected diffusion: {', '.join(option['name'] for option in options)}")
    return options

def choose_zimage_turbo_lora_model():
    env_choice = os.environ.get("ZIMAGE_TURBO_LORA_VARIANT")
    if env_choice:
        option = get_zimage_turbo_lora_option(env_choice)
        if option:
            print_info(f"Using environment variable ZIMAGE_TURBO_LORA_VARIANT={env_choice}: {option['name']}")
            return option
        print_warning(f"Invalid ZIMAGE_TURBO_LORA_VARIANT={env_choice}; defaulting to not downloading a LoRA.")
        return get_zimage_turbo_lora_option("none")

    if not sys.stdin.isatty():
        option = get_zimage_turbo_lora_option("none")
        print_info(f"No interactive input detected; defaulting to: {option['name']}")
        return option

    print("Choose whether to download a Z-Image-Turbo LoRA:")
    for index, option in enumerate(ZIMAGE_TURBO_LORA_MODEL_OPTIONS, start=1):
        print(f"  {index}. {option['name']}")
    choice = input("Select [1-2, default 1]: ").strip()
    option = get_zimage_turbo_lora_option(choice)
    if not option:
        print_warning("Invalid selection; defaulting to not downloading a LoRA.")
        option = get_zimage_turbo_lora_option("none")
    print_info(f"Selected LoRA: {option['name']}")
    return option

def get_zimage_turbo_model_specs(diffusion_options=None, lora_option=None):
    diffusion_options = diffusion_options or get_zimage_turbo_diffusion_options("official")
    specs = [
        dict(ZIMAGE_TURBO_TEXT_ENCODER_MODEL),
        *[dict(option) for option in diffusion_options],
        dict(ZIMAGE_TURBO_VAE_MODEL),
    ]
    if lora_option and lora_option.get("url"):
        specs.append(dict(lora_option))
    return specs

def resolve_model_target_path(model_spec):
    filename = model_spec.get("filename")
    if model_spec.get("filename_from_response") and not filename:
        return os.path.join(COMFYUI_MODELS_ROOT, model_spec["subdir"])
    if not filename:
        parsed = urllib.parse.urlparse(model_spec["url"])
        filename = urllib.parse.unquote(os.path.basename(parsed.path))
    if not filename:
        raise ValueError(f"Unable to determine the filename from the URL: {model_spec['url']}")
    return os.path.join(COMFYUI_MODELS_ROOT, model_spec["subdir"], filename)

def build_model_download_url(model_spec):
    url = model_spec["url"]
    token_env = model_spec.get("token_env")
    token = os.environ.get(token_env) if token_env else None
    if token_env and not token:
        raise RuntimeError(
            f"Downloading {url} requires setting the environment variable {token_env} first.\n"
            f"Example: export {token_env}=\"your_token_here\""
        )
    token_query_param = model_spec.get("token_query_param")
    if token and token_query_param:
        parsed = urllib.parse.urlparse(url)
        query = urllib.parse.parse_qsl(parsed.query, keep_blank_values=True)
        query = [(k, v) for k, v in query if k != token_query_param]
        query.append((token_query_param, token))
        url = urllib.parse.urlunparse(parsed._replace(query=urllib.parse.urlencode(query)))
    return url

def parse_huggingface_url(url):
    parsed = urllib.parse.urlparse(url)
    if parsed.netloc != "huggingface.co":
        return None
    parts = parsed.path.strip("/").split("/")
    if len(parts) < 5 or parts[2] != "resolve":
        raise ValueError(f"Unsupported Hugging Face download URL: {url}")
    return {
        "repo_id": "/".join(parts[:2]),
        "revision": urllib.parse.unquote(parts[3]),
        "filename": urllib.parse.unquote("/".join(parts[4:])),
    }

def hf_runtime_ready(python_path, hf_path):
    if not python_path or not hf_path:
        return False
    if not os.path.isfile(python_path) or not os.access(python_path, os.X_OK):
        return False
    if not os.path.isfile(hf_path) or not os.access(hf_path, os.X_OK):
        return False
    script = (
        "import importlib, sys\n"
        "from importlib.metadata import version\n"
        "try:\n"
        "    importlib.import_module('hf_xet')\n"
        "    hub_version = version('huggingface_hub')\n"
        "    parts = tuple(int(part) for part in hub_version.split('.')[:2])\n"
        "except Exception:\n"
        "    sys.exit(1)\n"
        "sys.exit(0 if parts >= (0, 32) else 1)\n"
    )
    result = subprocess.run([python_path, "-c", script], text=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return result.returncode == 0

def ensure_hf_cli():
    venv_python = "/venv/main/bin/python"
    venv_hf = "/venv/main/bin/hf"
    if hf_runtime_ready(venv_python, venv_hf):
        return venv_hf

    path_hf = shutil.which("hf")
    path_python = shutil.which("python3") or shutil.which("python")
    if hf_runtime_ready(path_python, path_hf):
        return path_hf

    uv_path = shutil.which("uv")
    if not os.path.isfile(venv_python) or not uv_path:
        raise RuntimeError("The official Hugging Face hf CLI/hf-xet is missing and cannot be installed automatically via /venv/main + uv.")

    print_info("Installing/upgrading the official Hugging Face CLI and hf-xet via /venv/main...")
    install = subprocess.run([
        uv_path,
        "pip",
        "--python", venv_python,
        "--no-cache-dir",
        "install",
        "--upgrade",
        "huggingface_hub>=0.32.0",
        "hf-xet",
    ], text=True)
    if install.returncode != 0 or not hf_runtime_ready(venv_python, venv_hf):
        raise RuntimeError("Failed to install the official Hugging Face hf CLI.")
    return venv_hf

def create_hf_task_cache(base_dir):
    os.makedirs(base_dir, exist_ok=True)
    return tempfile.mkdtemp(prefix=".vastai-hf-", dir=base_dir)

def cleanup_hf_task_cache(cache_dir):
    if cache_dir and os.path.isdir(cache_dir):
        shutil.rmtree(cache_dir)
        print_success(f"Cleaned up this run's Hugging Face download cache: {cache_dir}")

def download_huggingface_file(url, dest_path, cache_dir, hf_cli=None):
    if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print_success(f"Already exists, skipping: {dest_path} ({format_bytes(os.path.getsize(dest_path))})")
        return "skipped"

    try:
        hf_ref = parse_huggingface_url(url)
        hf_cli = hf_cli or ensure_hf_cli()
        stage_dir = tempfile.mkdtemp(prefix="download-", dir=cache_dir)
        hf_home = os.path.join(cache_dir, "hf-home")
        env = {
            **os.environ,
            "HF_HOME": hf_home,
            "HF_HUB_CACHE": os.path.join(hf_home, "hub"),
            "HF_XET_CACHE": os.path.join(hf_home, "xet"),
            "HF_ASSETS_CACHE": os.path.join(hf_home, "assets"),
        }
        print_info(f"Downloading with the official Hugging Face hf CLI: {hf_ref['repo_id']}/{hf_ref['filename']}")
        result = subprocess.run([
            hf_cli,
            "download",
            hf_ref["repo_id"],
            hf_ref["filename"],
            "--revision", hf_ref["revision"],
            "--local-dir", stage_dir,
        ], env=env, text=True)
        staged_file = os.path.join(stage_dir, hf_ref["filename"])
        if result.returncode != 0 or not os.path.isfile(staged_file) or os.path.getsize(staged_file) == 0:
            raise RuntimeError(f"hf download failed with exit code: {result.returncode}")
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        os.replace(staged_file, dest_path)
        print_success(f"Download complete: {dest_path} ({format_bytes(os.path.getsize(dest_path))})")
        return "success"
    except Exception as e:
        print_error(f"Hugging Face download failed: {os.path.basename(dest_path)} - {e}")
        return "failed"

def get_response_filename(response):
    content_disposition = response.headers.get("Content-Disposition") or ""
    match = re.search(r"filename\*=UTF-8''([^;]+)", content_disposition)
    if match:
        return urllib.parse.unquote(match.group(1).strip().strip('"'))
    match = re.search(r'filename="?([^";]+)"?', content_disposition)
    if match:
        return urllib.parse.unquote(match.group(1).strip())
    return ""

def cleanup_obsolete_zimage_models():
    removed = 0
    for path in ZIMAGE_OBSOLETE_MODELS:
        if os.path.exists(path):
            try:
                os.remove(path)
                removed += 1
                print_success(f"Deleted redundant old model: {path}")
            except Exception as e:
                print_error(f"Failed to delete redundant old model: {path} - {e}")
        else:
            print_info(f"Redundant old model does not exist, skipping: {path}")
    return removed

def download_file_with_progress(url, dest_path, timeout=60, filename_from_response=False):
    dest_is_dir = filename_from_response or os.path.isdir(dest_path)
    if not dest_is_dir and os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
        print_success(f"Already exists, skipping: {dest_path} ({format_bytes(os.path.getsize(dest_path))})")
        return "skipped"

    if dest_is_dir:
        os.makedirs(dest_path, exist_ok=True)
        download_dir = dest_path
    else:
        os.makedirs(os.path.dirname(dest_path), exist_ok=True)
        download_dir = os.path.dirname(dest_path)

    filename = os.path.basename(dest_path) if not dest_is_dir else "waiting for the server to return the filename"
    part_path = os.path.join(download_dir, f".{int(time.time())}.download.part") if dest_is_dir else dest_path + ".part"
    if os.path.exists(part_path):
        print_warning(f"Detected an incomplete download; restarting: {part_path}")
        os.remove(part_path)

    print_info(f"Starting download: {filename}")
    print_info(f"Save directory: {download_dir}")

    downloaded = 0
    start_time = time.time()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "vastai-manager/1.0"})
        with urllib.request.urlopen(request, timeout=timeout) as response:
            if dest_is_dir:
                response_filename = get_response_filename(response)
                if not response_filename:
                    parsed = urllib.parse.urlparse(response.geturl())
                    response_filename = urllib.parse.unquote(os.path.basename(parsed.path))
                if not response_filename or response_filename == "download":
                    raise RuntimeError("The server did not return a valid filename; unable to save under the original filename.")
                dest_path = os.path.join(download_dir, response_filename)
                filename = response_filename
                if os.path.exists(dest_path) and os.path.getsize(dest_path) > 0:
                    print_success(f"Already exists, skipping: {dest_path} ({format_bytes(os.path.getsize(dest_path))})")
                    return "skipped"
                print_info(f"Server filename: {filename}")
                print_info(f"Save path: {dest_path}")

            with open(part_path, "wb") as out_file:
                total = int(response.headers.get("Content-Length") or 0)
                while True:
                    chunk = response.read(1024 * 1024)
                    if not chunk:
                        break
                    out_file.write(chunk)
                    downloaded += len(chunk)
                    elapsed = max(time.time() - start_time, 0.001)
                    speed = downloaded / elapsed
                    if total:
                        percent = downloaded / total * 100
                        status = f"Progress: {percent:6.2f}% ({format_bytes(downloaded)} / {format_bytes(total)}) | {format_bytes(speed)}/s"
                    else:
                        status = f"Progress: {format_bytes(downloaded)} | {format_bytes(speed)}/s"
                    print(f"\r{Colors.BLUE}[INFO]{Colors.NC} {status}", end="", flush=True)
        print()
        os.replace(part_path, dest_path)
        print_success(f"Download complete: {dest_path} ({format_bytes(os.path.getsize(dest_path))})")
        return "success"
    except Exception as e:
        print()
        if os.path.exists(part_path):
            os.remove(part_path)
        print_error(f"Download failed: {filename} - {e}")
        return "failed"

def _download_zimage_models_impl(model_specs, task_name="Z-Image models", cleanup_obsolete=True):
    if cleanup_obsolete:
        cleanup_obsolete_zimage_models()
    results = {"success": 0, "skipped": 0, "failed": 0}
    hf_cache_dir = None
    hf_cli = None
    hf_cli_unavailable = False
    try:
        for index, model_spec in enumerate(model_specs, start=1):
            try:
                dest_path = resolve_model_target_path(model_spec)
            except Exception as e:
                print_error(str(e))
                results["failed"] += 1
                continue

            display_name = os.path.basename(dest_path) if os.path.basename(dest_path) else "saved under the server's original filename"
            print_info(f"[{index}/{len(model_specs)}] {model_spec['subdir']}/{display_name}")
            if parse_huggingface_url(model_spec["url"]):
                if hf_cache_dir is None:
                    hf_cache_dir = create_hf_task_cache(COMFYUI_MODELS_ROOT)
                if not (os.path.exists(dest_path) and os.path.getsize(dest_path) > 0) and hf_cli_unavailable:
                    results["failed"] += 1
                    continue
                if not (os.path.exists(dest_path) and os.path.getsize(dest_path) > 0) and hf_cli is None:
                    try:
                        hf_cli = ensure_hf_cli()
                    except Exception as e:
                        print_error(str(e))
                        hf_cli_unavailable = True
                        results["failed"] += 1
                        continue
                status = download_huggingface_file(
                    model_spec["url"],
                    dest_path,
                    hf_cache_dir,
                    hf_cli=hf_cli,
                )
            else:
                try:
                    download_url = build_model_download_url(model_spec)
                except Exception as e:
                    print_error(str(e))
                    results["failed"] += 1
                    continue
                status = download_file_with_progress(
                    download_url,
                    dest_path,
                    filename_from_response=model_spec.get("filename_from_response", False),
                )
            results[status] += 1
    finally:
        cleanup_hf_task_cache(hf_cache_dir)

    print("-" * 60)
    print_success(
        f"{task_name} download task finished: {results['success']} succeeded, {results['skipped']} skipped, {results['failed']} failed."
    )
    return results["failed"] == 0

def download_zimage_models():
    print_banner()
    print_info("Download ComfyUI Z-Image models")
    print_info(f"Target root directory: {COMFYUI_MODELS_ROOT}")
    _download_zimage_models_impl(get_zimage_model_specs())
    input("\nPress Enter to return to the menu...")

def download_zimage_turbo_models():
    print_banner()
    print_info("Download ComfyUI Z-Image-Turbo models (diffusion/LoRA optional, others default)")
    print_info(f"Target root directory: {COMFYUI_MODELS_ROOT}")
    diffusion_options = choose_zimage_turbo_diffusion_models()
    lora_option = choose_zimage_turbo_lora_model()
    _download_zimage_models_impl(get_zimage_turbo_model_specs(diffusion_options, lora_option))
    input("\nPress Enter to return to the menu...")

def is_running(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/tags", timeout=1) as r:
            return r.status == 200
    except: return False

# ==========================================
# Feature functions
# ==========================================
def _has_systemd():
    """Detect whether the current environment is running systemd (containers usually don't)."""
    return os.path.isdir("/run/systemd/system")

def _stop_existing_ollama():
    """Stop any ollama serve started by the official script or earlier runs, to avoid conflicts with the custom port/directory."""
    if _has_systemd():
        run_cmd("systemctl stop ollama.service 2>/dev/null", check=False)
    else:
        print_info("systemd not detected; skipping systemctl operations.")
    run_cmd("pkill -9 -f 'ollama serve'", check=False)


def _start_ollama_serve(port, host, wait_seconds=10):
    """Start ollama serve with the script-configured port and models directory; clean up old processes first."""
    os.makedirs(LOG_DIR, exist_ok=True)
    _stop_existing_ollama()
    time.sleep(1)
    env = {
        "OLLAMA_HOST": f"{host}:{port}",
        "OLLAMA_MODELS": MODELS_DIR,
        "OLLAMA_CONTEXT_LENGTH": "8192",
    }
    subprocess.Popen(
        f"nohup ollama serve >> {os.path.join(LOG_DIR, 'ollama.log')} 2>&1 &",
        shell=True,
        env={**os.environ, **env},
        preexec_fn=os.setpgrp,
    )
    for _ in range(max(1, wait_seconds)):
        time.sleep(1)
        if is_running(port):
            return True
    return is_running(port)


def install_ollama():
    print_banner()
    print_info("Step 1: Install/update Ollama and set the port")

    if not shutil.which("ollama"):
        print_info("Downloading and installing Ollama (official script)...")
        run_cmd("curl -fsSL https://ollama.com/install.sh | sh")
    else:
        print_success("Ollama is already installed.")

    # The official script automatically registers and starts ollama.service (default port 11434, the ollama user, and the default models directory),
    # which conflicts with this script's custom port/models directory. Disable and stop it so this script can manage Ollama itself.
    print_info("Stopping and disabling the Ollama service started by default by the official script, to avoid conflicts with the custom port/directory...")
    if _has_systemd():
        run_cmd("systemctl disable ollama.service 2>/dev/null", check=False)
    else:
        print_info("systemd not detected; skipping systemctl operations.")
    _stop_existing_ollama()

    config = load_config()
    new_port = prompt_for_ollama_port(config)
    save_config(new_port, config['host'])
    print_success(f"Port configured as: {new_port}")

    config = load_config()
    port, host = config['port'], config['host']

    # Once the port is confirmed, start the automated pipeline: start the service -> download and import the model
    print_info(f"Starting automated pipeline: launching the Ollama service and importing model {MODEL_NAME}...")
    if not _start_ollama_serve(port, host):
        print_error(f"Failed to start the Ollama service; aborting the remaining automation. Please check {os.path.join(LOG_DIR, 'ollama.log')}.")
        input("\nPress Enter to return to the menu...")
        return
    print_success(f"Ollama service started on port {port}.")

    _import_qwen_model(port)
    print_success("Step 1 automated pipeline completed.")
    input("\nPress Enter to return to the menu...")


def _import_qwen_model(port):
    """Download the GGUF and register it with the running Ollama; skip if it already exists. Does not start/stop the service; the caller must ensure the service is available."""
    print_info("Checking the model list...")
    models = run_cmd(f"OLLAMA_HOST=127.0.0.1:{port} ollama list", capture=True)
    if models and MODEL_NAME in models:
        print_success(f"Model {MODEL_NAME} already exists, skipping import.")
        return True

    os.makedirs(GGUF_DIR, exist_ok=True)
    gguf_path = os.path.join(GGUF_DIR, GGUF_FILENAME)
    if not os.path.exists(gguf_path):
        print_info("Downloading the GGUF file from Hugging Face (4.3GB)...")
        hf_cache_dir = create_hf_task_cache(GGUF_DIR)
        try:
            if download_huggingface_file(MODEL_URL, gguf_path, hf_cache_dir) != "success":
                print_error("GGUF download failed.")
                return False
        finally:
            cleanup_hf_task_cache(hf_cache_dir)

    modelfile = "/tmp/Modelfile_qwen"
    with open(modelfile, 'w') as f:
        f.write(f'FROM {gguf_path}\n')
        f.write('TEMPLATE """{{ if .System }}<|im_start|>system\n{{ .System }}<|im_end|>\n{{ end }}{{ if .Prompt }}<|im_start|>user\n{{ .Prompt }}<|im_end|>\n{{ end }}<|im_start|>assistant\n"""\n')

    print_info("Registering the model with Ollama...")
    if not run_cmd(f"ollama create {MODEL_NAME} -f {modelfile}", env={"OLLAMA_HOST": f"127.0.0.1:{port}"}):
        print_error("Model registration failed.")
        return False
    print_success("Model import complete!")
    return True

def init_qwen_model():
    print_banner()
    print_info("Step 2: Download and register the Qwen model")
    config = require_ollama_config()
    port = config['port']

    if not is_running(port):
        print_error(f"The Ollama service is not running on port {port}; please run menu option 4 to start the service first.")
        input("\nPress Enter to return to the menu...")
        return

    _import_qwen_model(port)
    input("\nPress Enter to return to the menu...")

def download_qwen_rapid_model():
    print_banner()
    print_info("Download ComfyUI Qwen-Rapid-AIO model")
    print_info(f"Target directory: {os.path.join(COMFYUI_MODELS_ROOT, 'checkpoints')}")
    _download_zimage_models_impl([QWEN_RAPID_AIO_MODEL])
    input("\nPress Enter to return to the menu...")

def download_wan22_i2v_fl_models():
    print_banner()
    print_info("Download the Wan 2.2 I2V models required by the video-i2v-fl-api-2 workflow")
    print_info(f"Target root directory: {COMFYUI_MODELS_ROOT}")
    print_warning("The full set of models is about 32.92 GB; please make sure you have enough disk space.")
    _download_zimage_models_impl(
        WAN22_I2V_FL_MODELS,
        task_name="Wan 2.2 I2V workflow models",
        cleanup_obsolete=False,
    )
    input("\nPress Enter to return to the menu...")

def manage_autostart():
    print_banner()
    print_info("Step 3: Set Ollama to start automatically on boot")

    # Detect whether systemd is supported
    has_systemd = os.path.isdir("/run/systemd/system")

    if is_root() and has_systemd:
        print_info("Systemd detected; configuring the service...")
        config = require_ollama_config()
        port, host = config['port'], config['host']
        content = f"""[Unit]
Description=Ollama AI Service
After=network.target

[Service]
Type=simple
User={os.getenv('SUDO_USER', 'root')}
Environment="OLLAMA_HOST={host}:{port}"
Environment="OLLAMA_MODELS={MODELS_DIR}"
ExecStart={shutil.which('ollama')} serve
Restart=always
RestartSec=3

[Install]
WantedBy=multi-user.target
"""
        try:
            with open("/etc/systemd/system/ollama.service", 'w') as f: f.write(content)
            if run_cmd("systemctl daemon-reload && systemctl enable ollama.service"):
                print_success("Auto-start on boot service configured successfully (Systemd)!")
            else:
                raise Exception("systemctl execution failed")
        except Exception as e:
            print_error(f"Systemd configuration failed: {e}")
            has_systemd = False # Force the crontab path

    if not has_systemd:
        print_info("Systemd is not supported in this environment; trying to configure via Crontab...")
        config = require_ollama_config()
        port = config['port']
        # Build the command to run on reboot
        script_path = os.path.abspath(__file__)
        cron_cmd = f"@reboot python3 {script_path} serve --port {port}\n"

        try:
            # Read the existing crontab
            current_cron = run_cmd("crontab -l", capture=True) or ""
            if script_path not in current_cron:
                new_cron = current_cron + "\n" + cron_cmd
                process = subprocess.Popen(['crontab', '-'], stdin=subprocess.PIPE)
                process.communicate(input=new_cron.encode())
                print_success("Auto-start on boot configured successfully via Crontab!")
            else:
                print_success("The Crontab entry already exists.")
        except Exception as e:
            print_error(f"Crontab configuration failed: {e}")
            print_info("Please try manually: (crontab -l ; echo '@reboot python3 ...') | crontab -")

    input("\nPress Enter to return to the menu...")

def manage_service(action):
    config = require_ollama_config() if action == "start" else load_config()
    port, host = config['port'], config['host']
    if action == "start":
        if is_running(port):
            print_warning(f"The service is already running on {port}.")
        else:
            print_info(f"Starting the Ollama service (port: {port})...")
            if _start_ollama_serve(port, host):
                print_success("Service started.")
            else:
                print_error("Failed to start; please check the logs.")
    elif action == "stop":
        print_info("Stopping the service...")
        _stop_existing_ollama()
        print_success("Service stopped.")

    input("\nPress Enter to return to the menu...")

# ==========================================
# Main menu entry points
# ==========================================
def ollama_menu():
    # On first entry, run a full health check once
    print_banner()
    print_info("Running system environment health check...")

    while True:
        config = load_config()
        port = config.get('port') or ""

        # 1. Check installation status
        ollama_path = shutil.which('ollama')
        ollama_ver = run_cmd("ollama --version", capture=True) if ollama_path else "Not installed"

        # 2. Check service status
        is_up = is_running(port) if port else False
        if port:
            status_str = f"{Colors.GREEN}● Running{Colors.NC}" if is_up else f"{Colors.RED}○ Stopped{Colors.NC}"
            port_label = port
        else:
            status_str = f"{Colors.YELLOW}○ Port not configured{Colors.NC}"
            port_label = "Not configured"

        # 3. Check existing models
        model_list = "None"
        if is_up:
            raw_models = run_cmd(f"OLLAMA_HOST=127.0.0.1:{port} ollama list", capture=True)
            if raw_models:
                # Extract the model name column
                lines = raw_models.split('\n')[1:]
                names = [l.split()[0] for l in lines if l.strip()]
                model_list = ", ".join(names) if names else "None"

        print_banner()
        print(f"{Colors.BOLD}Current system status:{Colors.NC}")
        print(f"  - Ollama binary: {Colors.CYAN}{ollama_ver}{Colors.NC} ({ollama_path or 'N/A'})")
        print(f"  - Background service status: {status_str} (port: {port_label})")
        print(f"  - Imported models: {Colors.YELLOW}{model_list}{Colors.NC}")
        print("-" * 60)

        print(f"  {Colors.BOLD}1.{Colors.NC} Install/update Ollama and configure the port")
        print(f"  {Colors.BOLD}2.{Colors.NC} Download and import the Qwen model (automatically skips existing ones)")
        print(f"  {Colors.BOLD}3.{Colors.NC} Configure Ollama to start on boot")
        print(f"  {Colors.BOLD}4.{Colors.NC} Start the background service")
        print(f"  {Colors.BOLD}5.{Colors.NC} Stop all Ollama processes")
        print(f"  {Colors.BOLD}6.{Colors.NC} View logs (Tail)")
        print(f"  {Colors.BOLD}0.{Colors.NC} Exit")
        print("-" * 60)

        choice = input(f"{Colors.BOLD}Select an option [0-6]: {Colors.NC}").strip()

        if choice == '1': install_ollama()
        elif choice == '2': init_qwen_model()
        elif choice == '3': manage_autostart()
        elif choice == '4': manage_service("start")
        elif choice == '5': manage_service("stop")
        elif choice == '6':
            log_path = os.path.join(LOG_DIR, 'ollama.log')
            if os.path.exists(log_path):
                os.system(f"tail -n 50 -f {log_path}")
            else:
                print_error("The log file does not exist yet.")
                time.sleep(2)
        elif choice == '0': break

def install_comfyui_custom_nodes():
    print_info("One-click install of ComfyUI custom extensions")
    target_root = Path(COMFYUI_CUSTOM_NODES_DIR)
    comfy_root = target_root.parent

    if not comfy_root.is_dir():
        print_error(f"ComfyUI directory does not exist: {comfy_root}")
        return False
    if not shutil.which("git"):
        print_error("git not found; unable to install custom extensions.")
        return False

    target_root.mkdir(parents=True, exist_ok=True)
    installed = []
    skipped = []
    failed = []

    for repo_url in COMFYUI_CUSTOM_NODE_REPOS:
        repo_name = repo_url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        target = target_root / repo_name
        is_new_install = not target.exists()
        if target.exists():
            print_warning(f"Already exists; repository contents will not be overwritten: {target}")
            skipped.append(repo_name)
        else:
            print_info(f"Installing {repo_name}...")
            clone = subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(target)],
                text=True,
            )
            if clone.returncode != 0:
                print_error(f"Clone failed: {repo_name}")
                failed.append(repo_name)
                continue

        requirements = target / "requirements.txt"
        if requirements.is_file():
            if not Path(VAST_VENV_ACTIVATE).is_file() or not shutil.which("uv"):
                print_error(f"Cannot install dependencies for {repo_name}: /venv/main or uv is missing.")
                failed.append(f"{repo_name} (dependencies)")
                if is_new_install:
                    installed.append(repo_name)
                continue
            dependency_install = subprocess.run([
                "bash", "-lc",
                f". {VAST_VENV_ACTIVATE} && uv pip --no-cache-dir install -r {requirements}",
            ], text=True)
            if dependency_install.returncode != 0:
                print_error(f"Dependency installation failed: {repo_name}")
                failed.append(f"{repo_name} (dependencies)")
                if is_new_install:
                    installed.append(repo_name)
                continue

        if is_new_install:
            installed.append(repo_name)
            print_success(f"Installation complete: {repo_name}")

    print("-" * 60)
    print_info(f"Newly installed: {len(installed)}; already existed (skipped): {len(skipped)}; failed: {len(failed)}")
    if failed:
        print_error("Failed items: " + ", ".join(failed))
        return False
    print_success(f"Custom extensions installed to {target_root}")
    print_warning("Please restart ComfyUI the usual way so the new extensions take effect.")
    return True

def main_menu():
    while True:
        print_banner()
        print(f"  {Colors.BOLD}1.{Colors.NC} Ollama service and model management")
        print(f"  {Colors.BOLD}2.{Colors.NC} Vast.ai ComfyUI local check (key directories/files/versions/startup chain)")
        print(f"  {Colors.BOLD}3.{Colors.NC} Vast.ai ComfyUI local upgrade (check → backup → upgrade → patch → restart the original way → verify)")
        print(f"  {Colors.BOLD}4.{Colors.NC} Download ComfyUI Qwen-Rapid-AIO model (automatically skips existing ones)")
        print(f"  {Colors.BOLD}5.{Colors.NC} Download ComfyUI Z-Image-Turbo models (diffusion/LoRA optional, others default)")
        print(f"  {Colors.BOLD}6.{Colors.NC} One-click install of ComfyUI custom extensions")
        print(f"  {Colors.BOLD}7.{Colors.NC} Download all models for the Wan 2.2 I2V workflow")
        print(f"  {Colors.BOLD}0.{Colors.NC} Exit")
        print("-" * 60)

        choice = input(f"{Colors.BOLD}Select an option [0-7]: {Colors.NC}").strip()

        if choice == '1': ollama_menu()
        elif choice == '2':
            vast_comfyui_check()
            input("\nPress Enter to return to the menu...")
        elif choice == '3':
            vast_comfyui_upgrade()
            input("\nPress Enter to return to the menu...")
        elif choice == '4': download_qwen_rapid_model()
        elif choice == '5': download_zimage_turbo_models()
        elif choice == '6':
            install_comfyui_custom_nodes()
            input("\nPress Enter to return to the menu...")
        elif choice == '7': download_wan22_i2v_fl_models()
        elif choice == '0': break

if __name__ == "__main__":
    if len(sys.argv) > 1:
        # Command-line mode
        parser = argparse.ArgumentParser()
        parser.add_argument("action", choices=[
            "serve",
            "ollama-menu",
            "init-model",
            "stop",
            "download-zimage-models",
            "download-zimage-turbo-models",
            "download-qwen-rapid-model",
            "vast-comfyui-check",
            "vast-comfyui-upgrade",
            "install-comfyui-custom-nodes",
            "download-wan22-i2v-fl-models",
        ])
        parser.add_argument("--port")
        parser.add_argument("--host")
        parser.add_argument("--ssh-host", help="Optional: used for remote debugging; if omitted, runs on the local machine")
        parser.add_argument("--ssh-port", help="Optional: used for remote debugging; must be provided together with --ssh-host")
        parser.add_argument("--ssh-key", default=VAST_DEFAULT_KEY, help="Optional: SSH private key for remote debugging")
        parser.add_argument("--ssh-user", default=VAST_DEFAULT_USER, help="Optional: SSH user for remote debugging")
        args = parser.parse_args()

        # If a port was passed on the command line, override the config
        if args.port:
            cfg = load_config()
            save_config(args.port, args.host or cfg['host'])

        if args.action == "serve": manage_service("start")
        elif args.action == "ollama-menu": ollama_menu()
        elif args.action == "init-model": init_qwen_model()
        elif args.action == "stop": manage_service("stop")
        elif args.action == "download-zimage-models":
            ok = _download_zimage_models_impl(get_zimage_model_specs())
            sys.exit(0 if ok else 1)
        elif args.action == "download-zimage-turbo-models":
            diffusion_options = choose_zimage_turbo_diffusion_models()
            lora_option = choose_zimage_turbo_lora_model()
            ok = _download_zimage_models_impl(get_zimage_turbo_model_specs(diffusion_options, lora_option))
            sys.exit(0 if ok else 1)
        elif args.action == "download-qwen-rapid-model":
            ok = _download_zimage_models_impl([QWEN_RAPID_AIO_MODEL])
            sys.exit(0 if ok else 1)
        elif args.action == "install-comfyui-custom-nodes":
            sys.exit(0 if install_comfyui_custom_nodes() else 1)
        elif args.action == "download-wan22-i2v-fl-models":
            ok = _download_zimage_models_impl(
                WAN22_I2V_FL_MODELS,
                task_name="Wan 2.2 I2V workflow models",
                cleanup_obsolete=False,
            )
            sys.exit(0 if ok else 1)
        elif args.action in ("vast-comfyui-check", "vast-comfyui-upgrade"):
            if bool(args.ssh_host) != bool(args.ssh_port):
                parser.error("--ssh-host and --ssh-port must be provided together; if neither is given, the script runs on the local machine by default")
            if args.action == "vast-comfyui-check":
                vast_comfyui_check(args.ssh_host, args.ssh_port, args.ssh_key, user=args.ssh_user)
            else:
                vast_comfyui_upgrade(args.ssh_host, args.ssh_port, args.ssh_key, user=args.ssh_user)
    else:
        main_menu()
