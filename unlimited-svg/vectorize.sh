#!/usr/bin/env bash
# Unlimited-SVG from the terminal.
#
# Starts the vLLM server (and loads the model) first, then asks for images one at a time.
# For each image it writes <name>.svg, and optionally <name>_animated.svg, next to the image,
# using the notebook's best settings: best of 17 candidates, scored against the input.
#
#   ./vectorize.sh
#
# Setup: the .venv-vllm environment from README.md. Stop with an empty path, "q" or Ctrl+C.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$HERE/.venv-vllm/bin/python"
cd "$HERE"

bold=$'\e[1m'; dim=$'\e[2m'; green=$'\e[32m'; red=$'\e[31m'; reset=$'\e[0m'

if [[ ! -x "$PY" ]]; then
  echo "${red}Missing $HERE/.venv-vllm. Create it first; see README.md.${reset}" >&2
  exit 1
fi

# A server that was already running before this script stays running afterwards.
if curl -sf "http://127.0.0.1:10000/health" >/dev/null 2>&1; then
  started_here=0
else
  started_here=1
fi

cleanup() {
  if [[ $started_here == 1 ]]; then
    echo
    echo "${dim}Stopping the vLLM server…${reset}"
    "$PY" -m scripts.cli stop || true
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM

echo "${bold}Unlimited-SVG${reset} · starting the server and loading the model (about 3–4 minutes)…"
"$PY" -m scripts.cli start

ask_yes_no() {  # ask_yes_no "question" default(y|n)
  local answer hint="[y/N]"
  [[ $2 == y ]] && hint="[Y/n]"
  read -r -p "$1 $hint " answer || return 1
  answer="${answer:-$2}"
  [[ ${answer,,} == y* ]]
}

while true; do
  echo
  read -r -e -p "${bold}Image path${reset} (empty to quit): " path || break
  path="${path#"${path%%[![:space:]]*}"}"; path="${path%"${path##*[![:space:]]}"}"   # trim
  path="${path%\"}"; path="${path#\"}"; path="${path%\'}"; path="${path#\'}"         # drop quotes
  [[ -z $path || $path == q ]] && break
  path="${path/#\~/$HOME}"
  # A pasted Windows path (C:\Users\…) works too under WSL.
  if [[ $path =~ ^[A-Za-z]:\\ ]] && command -v wslpath >/dev/null; then
    path="$(wslpath -u "$path")"
  fi
  if [[ ! -f $path ]]; then
    echo "${red}No such file: $path${reset}"
    continue
  fi
  case "${path,,}" in
    *.png|*.jpg|*.jpeg|*.webp) ;;
    *) echo "${red}Use a PNG, JPEG or WebP image.${reset}"; continue ;;
  esac

  args=(vectorize "$path")
  ask_yes_no "Also make the draw-on animated SVG?" y && args+=(--animated)

  out="${path%.*}.svg"
  if [[ -e $out ]] && ! ask_yes_no "$(basename "$out") already exists. Overwrite?" n; then
    continue
  fi

  "$PY" -m scripts.cli "${args[@]}" || echo "${red}Vectorizing failed; see the message above.${reset}"
done

echo "${green}Done.${reset}"
