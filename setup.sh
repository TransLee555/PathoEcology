#!/usr/bin/env bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
case "${1:-install}" in
  -h|--help) echo 'Usage: bash setup.sh [check|stage MEDIA|prepare|install [MEDIA]|doctor|start|enable|stop]'; exit 0 ;;
  check) sha256sum --check SHA256SUMS; exit ;;
  stage|install|prepare|doctor|start|enable|stop) ;;
  *) echo 'Usage: bash setup.sh [check|stage|prepare|install|doctor|start|enable|stop]' >&2; exit 2 ;;
esac
[ "$(uname -sm)" = 'Linux x86_64' ] || { echo 'Linux x86-64 required'; exit 1; }
root="$HOME/.local/share/pathoecology-1.1"
venv="$root/launcher"
exe="$venv/bin/pathoecology"
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
mode=${1:-install}
if [[ $mode = stage || $mode = prepare || $mode = install ]]; then
  export PIP_DISABLE_PIP_VERSION_CHECK=1
  if [[ $mode = stage ]]; then
    if [[ -z "${2:-}" ]]; then echo 'Provide a dedicated directory for the institution installation media.' >&2; exit 2; fi
    unset PATHOECOLOGY_MEDIA
  elif [[ -n "${2:-}" ]]; then
    export PATHOECOLOGY_MEDIA="$(realpath -e -- "$2")"
    (cd "$PATHOECOLOGY_MEDIA" && sha256sum --check --quiet MEDIA.sha256)
    export PIP_NO_INDEX=1 PIP_FIND_LINKS="$PATHOECOLOGY_MEDIA/launcher"
    export UV_OFFLINE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
    unset HF_TOKEN HUGGING_FACE_HUB_TOKEN HUGGINGFACE_HUB_TOKEN
  else
    unset PATHOECOLOGY_MEDIA
  fi
  sha256sum --check SHA256SUMS
  py=${PYTHON310:-python3.10}
  "$py" -c 'import sys;assert sys.version_info[:2]==(3,10),"Use Python 3.10"'
  mkdir -p "$root"
  if [[ ! -x "$venv/bin/python" ]]; then "$py" -m venv "$venv"; fi
  "$venv/bin/python" -m pip install --upgrade ./pathoecology-1.1.1-cp310-cp310-linux_x86_64.whl
  "$venv/bin/python" -m pip install --no-deps --force-reinstall ./pathoecology-1.1.1-cp310-cp310-linux_x86_64.whl
  if [[ $mode != stage ]]; then
    "$exe" --home "$root" resources install "$PWD/PathoEcology-resources-1.1.1.tar"
    if [[ $mode = prepare ]]; then "$exe" --home "$root" doctor; exit; fi
  fi
  if [[ -z "${PATHOECOLOGY_MEDIA:-}" && -z "${HF_TOKEN:-}" && -t 0 ]]; then
    read -rsp 'Personal Hugging Face read token (Enter uses saved credentials or cache): ' HF_TOKEN
    echo
    if [[ -n "$HF_TOKEN" ]]; then export HF_TOKEN; else unset HF_TOKEN; fi
  fi
  if [[ $mode = stage ]]; then
    "$venv/bin/python" stage.py "$2"
    exit
  fi
  "$exe" --home "$root" --gpu 0 install
  unset HF_TOKEN
  "$exe" --home "$root" doctor
  printf '%s\n' 'Ready. Start with bash setup.sh start or enable the per-user service with bash setup.sh enable.'
elif [[ $mode = doctor ]]; then
  "$exe" --home "$root" doctor
elif [[ $mode = start ]]; then
  exec "$exe" --home "$root" --host 127.0.0.1 --port 8808 --gpu 0 serve
elif [[ $mode = enable ]]; then
  [[ -x "$exe" && -s "$root/applications/1.1.1/upstream_model_receipt.json" ]] || { echo 'Finish installation first.'; exit 1; }
  mkdir -p "$HOME/.config/systemd/user" "$HOME/.local/share/applications"
  install -m 600 pathoecology.service "$HOME/.config/systemd/user/"
  systemctl --user daemon-reload
  systemctl --user enable --now pathoecology.service
  install -m 644 PathoEcology.desktop "$HOME/.local/share/applications/"
  echo 'Use PathoEcology Research in the application menu after the service is ready.'
else
  systemctl --user disable --now pathoecology.service
fi
