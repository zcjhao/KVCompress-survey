#!/usr/bin/env bash
# Official KIVI environment (separate conda env, transformers 4.43.1 as KIVI pins), on the same VM as
# setup_duoattention_official.sh (reuses its Miniforge, g++-12 and the downloaded model).
# Pinned result: requirements-kivi-official.lock.txt
set -ex
source ~/miniforge3/etc/profile.d/conda.sh
conda create -yn kivi python=3.10 || true
E=$HOME/miniforge3/envs/kivi
cd ~; [ -d KIVI ] || git clone https://github.com/jy-yuan/KIVI.git
git -C KIVI checkout 876b4d2d08e3b1d5f70d0969c299d8c7c42ddfb6
cd KIVI
$E/bin/pip install torch==2.4.1 --index-url https://download.pytorch.org/whl/cu124
$E/bin/pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
$E/bin/pip install -e .
export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:/usr/bin:/bin:$E/bin CC=/usr/bin/gcc CXX=/usr/bin/g++-12 TORCH_CUDA_ARCH_LIST=8.0
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS NVCC_PREPEND_FLAGS
(cd quant && $E/bin/pip install -e . --no-build-isolation)
$E/bin/python -c "import torch, flash_attn, kivi_gemv, transformers; print('KIVI_IMPORT_OK', torch.__version__, transformers.__version__)"
