#!/usr/bin/env bash
# Default demo (about 5 to 10 min): the 17 cases without random draws, then the comparison with the papers.
# The verdict is FAIL when one of the IROS checks fails; docker/run_all.sh adds the 90 seeded runs.
set -euo pipefail
exec bash "$(dirname "$0")/run_all.sh" --demo
