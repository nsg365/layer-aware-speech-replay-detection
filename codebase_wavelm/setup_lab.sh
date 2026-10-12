#!/usr/bin/env bash
# ==============================================================================
# Environment Verification Script for Lab GPU Machine (Conda: nihar_sagar)
# ==============================================================================
set -euo pipefail

# Require the existing Conda environment; never create or activate a separate venv
if [ "${CONDA_DEFAULT_ENV:-}" != "nihar_sagar" ]; then
    echo "ERROR: Activate the nihar_sagar Conda environment first."
    echo "Run: conda activate nihar_sagar"
    exit 1
fi

echo "============================================================"
echo " 1. Conda & Python Environment"
echo "============================================================"
echo "Active Conda Environment : ${CONDA_DEFAULT_ENV}"
echo "Python Executable        : $(which python)"
echo "Python Version           : $(python --version 2>&1)"

echo "============================================================"
echo " 2. GPU & PyTorch CUDA Availability"
echo "============================================================"
if command -v nvidia-smi &> /dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total,memory.free --format=csv,noheader || nvidia-smi
else
    echo "WARNING: nvidia-smi command not found."
fi

python -c "
import torch
print(f'PyTorch Version          : {torch.__version__}')
print(f'CUDA Available           : {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'CUDA Device Count        : {torch.cuda.device_count()}')
    print(f'Current GPU Device       : {torch.cuda.get_device_name(0)}')
else:
    print('ERROR: PyTorch does NOT detect CUDA. Check GPU driver / PyTorch build.')
"

echo "============================================================"
echo " 3. Checking Required Project Packages"
echo "============================================================"
python -c "
import sys

required_pkgs = [
    'torch',
    'torchvision',
    'torchaudio',
    'transformers',
    'librosa',
    'soundfile',
    'sklearn',
    'tqdm',
    'numpy',
    'matplotlib'
]

missing = []
for pkg in required_pkgs:
    try:
        __import__(pkg)
        print(f'  [OK] {pkg}')
    except ImportError:
        print(f'  [MISSING] {pkg}')
        missing.append(pkg)

if missing:
    print('\nERROR: The following required package(s) are missing in the nihar_sagar environment:')
    print('       ' + ', '.join(missing))
    print('\nTo install them into your active Conda environment without touching system packages, run:')
    print(f'       conda activate nihar_sagar')
    print(f'       pip install {\" \".join(missing)}')
    sys.exit(1)
else:
    print('\nAll required project packages are installed and importable!')
"

echo "============================================================"
echo " 4. Audio Decoding Dependency Check"
echo "============================================================"
if command -v ffmpeg &> /dev/null; then
    echo "  [OK] ffmpeg found: $(which ffmpeg)"
else
    echo "  [NOTICE] ffmpeg not found. If FLAC audio loading issues arise, install via system package manager or conda."
fi

echo "============================================================"
echo " Environment verification completed successfully!"
echo "============================================================"
