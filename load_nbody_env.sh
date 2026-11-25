
#!/bin/bash

# ============================================================
# ASTR Synthetic CMD - Rivanna Environment
# ============================================================

NBODY_ENV="/home/wyz5rge/.conda/envs/nbody-v2"

# ------------------------------------------------------------
# 1. Load Miniforge and activate Python environment
# ------------------------------------------------------------

# Only reinitialize Conda if the correct environment is not
# already active with the correct Python interpreter.
if [[ "${CONDA_PREFIX:-}" != "$NBODY_ENV" ]] ||
   [[ "$(command -v python)" != "$NBODY_ENV/bin/python" ]]; then

    # Deactivate existing Conda environment, if present
    if type conda &>/dev/null; then
        conda deactivate 2>/dev/null || true
    fi

    # Reset UVA modules
    module purge || return 1
    module load miniforge/26.9.4 || return 1

    # Initialize Conda Bash integration
    eval "$(conda shell.bash hook)" || return 1

    # Activate nbody-v2
    conda activate "$NBODY_ENV" || return 1
fi

# UVA Miniforge may place its Python 3.14 ahead of our Python
# 3.11 in PATH. Ensure nbody-v2 always takes precedence.
if [[ "${PATH%%:*}" != "$NBODY_ENV/bin" ]]; then
    export PATH="$NBODY_ENV/bin:$PATH"
fi

hash -r

# Verify the active Python environment
if ! python - "$NBODY_ENV" <<'PY'
import os
import sys

expected = os.path.realpath(sys.argv[1])
actual = os.path.realpath(sys.prefix)

if actual != expected:
    print("ERROR: Incorrect Python environment")
    print("Expected:", expected)
    print("Actual:", actual)
    sys.exit(1)
PY
then
    return 1
fi

# ------------------------------------------------------------
# 2. Simulation data
# ------------------------------------------------------------

export PROTOCLUSTER_DATA="/standard/Tan_JC/backup_protoclusters/multiples"

# ------------------------------------------------------------
# 3. SPISEA model and atmosphere data
# ------------------------------------------------------------

export PYSYN_CDBS="/home/wyz5rge/SPISEA/cdbs"
export SPISEA_MODELS="/home/wyz5rge/SPISEA"

# ------------------------------------------------------------
# 4. Local Python source repositories
# ------------------------------------------------------------

# Add directories without duplicating existing PYTHONPATH entries
add_pythonpath() {
    case ":${PYTHONPATH:-}:" in
        *":$1:"*) ;;
        *) export PYTHONPATH="$1${PYTHONPATH:+:$PYTHONPATH}" ;;
    esac
}

# SPISEA source code
add_pythonpath "/home/wyz5rge/SPISEA"

# TurbulentClusterModel
# Enables: from nbody62spisea import converter
add_pythonpath "/home/wyz5rge/TurbulentClusterModel"

# Synthetic CMD generator
# Enables: import interpolator
add_pythonpath "/home/wyz5rge/synthetic-cmd-dev/cmd_generator"

# Note: nbody6tools and AMUSE are installed directly
# into nbody-v2, so they don't need PYTHONPATH entries.

# ------------------------------------------------------------
# 5. Numerical threading
# ------------------------------------------------------------

# Avoid unnecessary oversubscription during small jobs.
# Override these variables before sourcing if needed.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-1}"

# ------------------------------------------------------------
# 6. Environment summary
# ------------------------------------------------------------

echo "=========================================="
echo "ASTR Synthetic CMD Environment"
echo "=========================================="
echo "Python: $(command -v python)"
python --version
echo "Conda environment: ${CONDA_DEFAULT_ENV:-unknown}"
echo "SPISEA models: $SPISEA_MODELS"
echo "SPISEA CDBS: $PYSYN_CDBS"
echo "Simulation data: $PROTOCLUSTER_DATA"
echo "=========================================="
