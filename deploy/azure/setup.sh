#!/usr/bin/env bash
# One-command deployment of the Indic Climate Stance web app on an Azure Ubuntu virtual machine
# (16 GB RAM or more, e.g. Standard_E2s_v5 or Standard_B4ms; Ubuntu 22.04 or 24.04).
# Run on the VM as the admin user you created:
#
#   curl -fsSL https://raw.githubusercontent.com/Aakash25-11-04/Climate_Stance_Indic/main/deploy/azure/setup.sh | bash
#
# Safe to run again: it updates the code and restarts the app.
set -euo pipefail

REPO_URL="https://github.com/Aakash25-11-04/Climate_Stance_Indic.git"
MODEL_REPO="Aakash25-11-04/Climate_Stance_Indic"
APP_DIR="$HOME/Climate_Stance_Indic"
PORT=7860
HF_HOME_DIR="$HOME/.cache/huggingface"

echo "== 0/5 network: Azure VMs have no IPv6 by default, and tools that try IPv6 first time out; use IPv4"
printf 'net.ipv6.conf.all.disable_ipv6=1\nnet.ipv6.conf.default.disable_ipv6=1\n' | sudo tee /etc/sysctl.d/99-no-ipv6.conf >/dev/null
sudo sysctl -q --system
# Modern TLS clients (Python 3.11 builds with OpenSSL 3.5, uv) send a large ClientHello with post-quantum key
# shares; on some Azure network paths full-size 1500-byte packets are dropped and the TLS handshake times out
# (curl with the older system OpenSSL still works). A 1400-byte MTU fixes it; a small service keeps it after reboots.
NIC=$(ip route show default | awk '{print $5; exit}')
sudo tee /etc/systemd/system/mtu-fix.service >/dev/null <<EOF
[Unit]
Description=Lower MTU so large TLS handshakes are not dropped
After=network-online.target
Wants=network-online.target

[Service]
Type=oneshot
ExecStart=/usr/sbin/ip link set $NIC mtu 1400
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable --now mtu-fix.service

echo "== 1/5 system packages"
sudo apt-get update -y
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y git curl

echo "== 2/5 code"
if [ -d "$APP_DIR/.git" ]; then
  git -C "$APP_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$APP_DIR"
fi
cd "$APP_DIR"

echo "== 3/5 Python 3.11 environment (uv) and packages"
if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"
export UV_HTTP_TIMEOUT=300          # be patient with slow downloads
retry() { for i in 1 2 3; do "$@" && return 0; echo "retrying ($i/3) in 20 s..."; sleep 20; done; return 1; }
uv venv .venv --python 3.11 --allow-existing
retry uv pip install --python .venv/bin/python torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu
retry uv pip install --python .venv/bin/python -r deploy/azure/requirements-server.txt
retry uv pip install --python .venv/bin/python -e . --no-deps

echo "== 4/5 download the model (about 8 GB) and the BGE-M3 encoder (about 2.3 GB); slow the first time"
HF_HOME="$HF_HOME_DIR" .venv/bin/python - <<EOF
from huggingface_hub import snapshot_download
snapshot_download("$MODEL_REPO")
snapshot_download("BAAI/bge-m3")
print("model files ready")
EOF

echo "== 5/5 run the app as a service (starts on boot, restarts if it crashes)"
sudo tee /etc/systemd/system/stance-app.service >/dev/null <<EOF
[Unit]
Description=Indic Climate Stance web app
After=network-online.target
Wants=network-online.target

[Service]
User=$USER
WorkingDirectory=$APP_DIR
Environment=STANCE_MODEL_REPO=$MODEL_REPO
Environment=GRADIO_SERVER_NAME=0.0.0.0
Environment=GRADIO_SERVER_PORT=$PORT
Environment=PYTHONUTF8=1
Environment=PYTHONUNBUFFERED=1
Environment=HF_HOME=$HF_HOME_DIR
Environment=HF_HUB_OFFLINE=1
ExecStart=$APP_DIR/.venv/bin/python app.py
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF
sudo systemctl daemon-reload
sudo systemctl enable stance-app
sudo systemctl restart stance-app

echo
echo "Done. The app is now loading the 11 models (about 1-3 minutes)."
echo "Watch it with:  sudo journalctl -u stance-app -f     (wait for 'Running on local URL', then Ctrl+C)"
echo "Then open:      http://<your VM's public IP>:$PORT"
echo "Port $PORT must be allowed in the VM's network settings (deploy/azure/README.md, step 3)."
