#!/usr/bin/env bash
# Build Block-Sparse-Attention with the image's complete CUDA 12.9 toolkit (no conda activation flags).
set -ex
E=$HOME/miniforge3/envs/duo
export CUDA_HOME=/usr/local/cuda-12.9
export PATH=$CUDA_HOME/bin:/usr/bin:/bin:$E/bin CC=/usr/bin/gcc CXX=/usr/bin/g++-12
unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS NVCC_PREPEND_FLAGS
export MAX_JOBS=$(nproc) BLOCK_SPARSE_ATTN_CUDA_ARCHS=80
cd ~/Block-Sparse-Attention
nvcc --version | tail -1
$E/bin/python -c "import torch; print(torch.__version__, torch.version.cuda)"
$E/bin/python setup.py install
cd ~
$E/bin/python -c "import torch, flash_attn, flashinfer, block_sparse_attn, duo_attn; print('IMPORT_OK', torch.__version__, torch.cuda.is_available())"
echo BUILD_DONE
