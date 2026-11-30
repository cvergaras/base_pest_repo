#!/bin/bash
set -euo pipefail        # abort on any non-zero exit

# The sweep exports CLARENA_VENV / LD_PRELOAD / PATH / GLM_* (see
# env_petrichor.sh); pestpp-swp and srun both pass the environment through.
# Re-activate defensively so a worker also works from a bare shell.
if [ -n "${CLARENA_VENV:-}" ] && [ -z "${VIRTUAL_ENV:-}" ]; then
    # shellcheck disable=SC1091
    source "$CLARENA_VENV/bin/activate"
fi

python tropical_pre.py
rm -f coupled_done.flag
python tropical_dyn.py
test -f coupled_done.flag || { echo 'tropical_dyn.py did not complete (GLM/AED STOP?)'; exit 1; }
python postprocessing.py
python lake_obs.py
