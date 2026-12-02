#!/usr/bin/env bash
set -euo pipefail

# Test released GitHub sources, not a local checkout or an active user profile.
repo=https://github.com/davidandrewcope/agent-ondemand.git
source=github:davidandrewcope/agent-ondemand
old=39814071363d457dc1b56369320b72457141e5b5
ref=${AGENT_ONDEMAND_INSTALL_REF:-main}
omp=$(command -v omp)
if [[ $ref =~ ^[[:xdigit:]]{40}$ ]]; then
  expected=$ref
else
  expected=$(git ls-remote --exit-code "$repo" "refs/heads/$ref" "refs/tags/$ref" "refs/tags/$ref^{}" | tail -1 | cut -f1)
fi
[[ $expected =~ ^[[:xdigit:]]{40}$ && $expected != "$old" ]]

root=$(mktemp -d)
trap 'rm -rf -- "$root"' EXIT
home=$root/home
profile=$home/.omp/profiles/release
mkdir -p "$root/work" "$root/tmp" "$profile/agent"
cd "$root/work"
run() {
  local name=$1
  shift
  env -i HOME="$home" TMPDIR="$root/tmp" PATH=/usr/bin:/bin OMP_PROFILE="$name" \
    GIT_CONFIG_NOSYSTEM=1 GIT_TERMINAL_PROMPT=0 AGENT_ONDEMAND_DIAGNOSTICS=1 "$omp" "$@"
}

presets=$profile/agent/agent-ondemand.yml
printf '%s\n' 'presets: {release-probe: {executable: /must-not-run/llama-server, model: /missing/model.gguf}}' > "$presets"
cp "$presets" "$root/original.yml"

check_revision() {
  grep -qF "agent-ondemand@${source}#${1:0:7}" "$profile/plugins/bun.lock"
  run release plugin list --json | jq -e '.npm | any(.name == "agent-ondemand" and .enabled)' >/dev/null
}
check_catalog() {
  run release models ondemand --json 2>"$root/diagnostics" |
    jq -e --argjson selectors "$1" '[.models[].selector] == $selectors' >/dev/null
  if grep -q '"event":"starting"' "$root/diagnostics" || compgen -G "$root/tmp/agent-ondemand-*" >/dev/null; then
    printf 'Catalog lookup tried to start an engine\n' >&2
    exit 1
  fi
}

run release --version
run release plugin install "$source#$old"
check_revision "$old"
check_catalog '["ondemand/release-probe"]'
run neighbor plugin list --json | jq -e '.npm | all(.name != "agent-ondemand")' >/dev/null
printf 'Installed and discovered GitHub revision %s in one profile only\n' "$old"

# Switching a pin requires reinstalling the same package from the new Git ref.
run release plugin install "$source#$ref"
check_revision "$expected"
check_catalog '["ondemand/release-probe"]'
# In the absence of a new remote revision this must keep the same installed ref.
run release plugin upgrade agent-ondemand
check_revision "$expected"
cmp "$presets" "$root/original.yml"
printf 'Switched to GitHub revision %s and re-resolved %s with plugin upgrade\n' "$expected" "$ref"

run release plugin uninstall agent-ondemand
run release plugin list --json | jq -e '.npm | all(.name != "agent-ondemand")' >/dev/null
check_catalog '[]'
test ! -e "$profile/plugins/node_modules/agent-ondemand"
cmp "$presets" "$root/original.yml"
printf 'Uninstalled the plugin; the user-owned preset was preserved\n'
