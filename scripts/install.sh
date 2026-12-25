#!/usr/bin/env bash
set -euo pipefail

IRIS_HOME="${IRIS_HOME:-$HOME/.iris}"
REPO_URL="${IRIS_REPO_URL:-https://github.com/Shrisal/Iris-Agent.git}"
INSTALL_DIR="${IRIS_INSTALL_DIR:-$IRIS_HOME/agent}"

echo "==> Installing Iris Agent into $INSTALL_DIR"
mkdir -p "$IRIS_HOME" "$IRIS_HOME/sessions" "$IRIS_HOME/skills" "$IRIS_HOME/plans" "$IRIS_HOME/backups" "$IRIS_HOME/gateway"

if [ -d "$INSTALL_DIR/.git" ]; then
  echo "==> Updating existing checkout"
  git -C "$INSTALL_DIR" pull --ff-only
else
  git clone "$REPO_URL" "$INSTALL_DIR"
fi

if command -v uv >/dev/null 2>&1; then
  echo "==> Installing with uv"
  uv venv "$INSTALL_DIR/.venv"
  uv pip install --python "$INSTALL_DIR/.venv/bin/python" -e "$INSTALL_DIR[tui]"
else
  echo "==> Installing with python3 -m venv"
  python3 -m venv "$INSTALL_DIR/.venv"
  "$INSTALL_DIR/.venv/bin/pip" install --upgrade pip
  "$INSTALL_DIR/.venv/bin/pip" install -e "$INSTALL_DIR[tui]"
fi

if [ ! -f "$IRIS_HOME/config.yaml" ] && [ -f "$INSTALL_DIR/cli-config.yaml.example" ]; then
  cp "$INSTALL_DIR/cli-config.yaml.example" "$IRIS_HOME/config.yaml"
fi

if [ ! -f "$IRIS_HOME/.env" ] && [ -f "$INSTALL_DIR/.env.example" ]; then
  cp "$INSTALL_DIR/.env.example" "$IRIS_HOME/.env"
  chmod 600 "$IRIS_HOME/.env"
fi

mkdir -p "$HOME/.local/bin"
ln -sf "$INSTALL_DIR/.venv/bin/iris" "$HOME/.local/bin/iris"

echo ""
echo "Iris Agent installed!"
echo "  Run: $HOME/.local/bin/iris setup"
echo "  Then: iris"
