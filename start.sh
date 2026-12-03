#!/usr/bin/env bash
# Launch in a Git-ignored personal project beside the public source.
set -euo pipefail
repo=$(cd -- "$(dirname -- "$0")" && pwd -P)
project="$repo/local-project"
case "${1:-open}" in
  restore-pymol)
    conda create --yes --prefix "$project/.runtime/pymol" --override-channels -c conda-forge 'python=3.12' 'pymol-open-source=3.1.0'
    "$project/.runtime/pymol/bin/python" -I -c 'import pymol2; p=pymol2.PyMOL(); p.start(); assert p.cmd.get_version()[0] == "3.1.0"; p.stop()'
    ;;
  open)
    if [[ ! -x "$repo/.venv/bin/md-research-agent" ]]; then echo '请先按 README.md 安装到 .venv。' >&2; exit 2; fi
    mkdir -p "$project"
    if [[ ! -e "$project/PROJECT.md" ]]; then printf '%s\n' '# 研究交接记录' > "$project/PROJECT.md"; fi
    if [[ ! -e "$project/research-project.json" ]]; then printf '%s\n' '{"format":1,"examples":[]}' > "$project/research-project.json"; fi
    if (( $# )); then shift; fi
    exec "$repo/.venv/bin/md-research-agent" workbench serve --project "$project" --example-results "$repo/examples/1L2Y-results" "$@"
    ;;
  *) echo 'Usage: bash start.sh [open [--port PORT] | restore-pymol]' >&2; exit 2 ;;
esac
