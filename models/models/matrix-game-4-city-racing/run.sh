#!/usr/bin/env bash
set -euo pipefail

usage() {
  echo "Usage: bash run.sh {download|verify|render INPUT OUTPUT [realtime|quality]|serve}" >&2
  exit 2
}

[[ $# -gt 0 ]] || usage
action=$1
shift
: "${MATRIX_GAME_SRC:?Set MATRIX_GAME_SRC to the pinned Matrix-Game-4 source directory}"
source_dir=$(cd "$MATRIX_GAME_SRC" && pwd -P)
revision=51913b2bfa78a6d54de912b8348b1d318f4d36e2
if [[ $(git -C "$source_dir" rev-parse HEAD) != "$revision" ]]; then
  echo "Expected Matrix-Game source revision $revision" >&2
  exit 1
fi
python=${PYTHON:-python3}
resources=$(realpath -m -- "${MATRIX_GAME_RESOURCES:-$source_dir/resources}")
hub_revision=2c53100457da7abcf0e966f75637c644d3423a63

case "$action" in
  download|verify)
    [[ $# -eq 0 ]] || usage
    cd "$source_dir"
    for manifest in releases/models.json releases/game-assets.json; do
      args=(--manifest "$manifest" --scene racing --resources "$resources")
      if [[ $action == download ]]; then
        args+=(--repo-id Skywork/Matrix-Game-4.0 --repo-type model --revision "$hub_revision")
      fi
      "$python" -m matrix_game.cli "$action" "${args[@]}"
    done
    ;;
  render)
    [[ $# -eq 2 || $# -eq 3 ]] || usage
    input=$(realpath -e -- "$1")
    output=$(realpath -m -- "$2")
    preset=${3:-realtime}
    [[ $preset == realtime || $preset == quality ]] || usage
    cd "$source_dir"
    exec "$python" -m matrix_game.cli render --scene racing --resources "$resources" \
      --input "$input" --output "$output" --preset "$preset" --prompt-mode fixed --seed 0
    ;;
  serve)
    [[ $# -eq 0 ]] || usage
    cd "$source_dir"
    export PYTHON="$python"
    export STUDIO_MEDIA_MAXRATE_KBPS="${STUDIO_MEDIA_MAXRATE_KBPS:-6500}"
    exec bash scripts/serve.sh --scene racing --resources "$resources" \
      --preset realtime --prompt-mode fixed --fps 24 --port 8025 --whep-port 8890
    ;;
  *) usage ;;
esac
