#!/usr/bin/env bash
# Run every case (107 cases, 1 to 2 h with 3 processes) and evaluate. OUT_DIR keeps the states.
# With "--logs-vehicle" (and "--demo" for the short set) the runs use the vehicle parameters behind the
# published ACC 2024 logs; these runs are not scored.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${OUT_DIR:-$(mktemp -d)}"
jobs="${CASE_JOBS:-3}"
run_one() {
    local out="$1" here="$2" name="$3"
    shift 3
    if [ ! -s "$out/$name.npz" ]; then
        python "$here/run_case.py" "$@" --out "$out/$name.npz" > "$out/$name.log" 2>&1 \
            || echo "[case] $name: ERROR, see $out/$name.log"
    fi
    grep -h '^\[case\]' "$out/$name.log" || true
}
export -f run_one
python "$here/list_cases.py" "$@" \
    | xargs -P "$jobs" -L 1 bash -c 'run_one "$@"' _ "$out" "$here"
python "$here/evaluate.py" "$out"
