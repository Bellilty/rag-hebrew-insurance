#!/bin/bash
# Script to activate the virtual environment for this project

# Deactivate conda if active
if [ -n "$CONDA_DEFAULT_ENV" ]; then
    echo "Deactivating conda environment: $CONDA_DEFAULT_ENV"
    conda deactivate
fi

# Activate venv
source .venv/bin/activate

echo "✓ Virtual environment activated!"
echo "Python: $(which python)"
echo "Pip: $(which pip)"

