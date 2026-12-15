#!/usr/bin/env bash
# Official DuoAttention environment on a GCP Deep Learning VM (common-cu129-ubuntu-2204-nvidia-580, A100).
# Follows the duo-attention README "Training and Evaluation Environment", with the build-only deviations
# listed in reports/official-duoattention-kivi-efficiency.md. Installs into ~/miniforge3/envs/duo and
# clones duo-attention and Block-Sparse-Attention into $HOME. Pinned result: requirements-duoattention-official.lock.txt
set -exo pipefail   # no -u: conda activate.d scripts reference unset variables
cd ~
[ -d ~/miniforge3 ] || { wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O mf.sh; bash mf.sh -b -p ~/miniforge3; }
source ~/miniforge3/etc/profile.d/conda.sh
conda create -yn duo python=3.10 || true
E=$HOME/miniforge3/envs/duo
$E/bin/pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
$E/bin/pip install transformers==4.45.2 accelerate sentencepiece datasets wandb zstandard matplotlib huggingface_hub==0.25.2
$E/bin/pip install tensor_parallel==2.0.0 'setuptools<70'   # tensor_parallel imports pkg_resources
$E/bin/pip install ninja packaging
$E/bin/pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
$E/bin/pip install seaborn rouge_score einops pandas
$E/bin/pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.4/
[ -d duo-attention ] || git clone https://github.com/mit-han-lab/duo-attention.git
git -C duo-attention checkout fe93c314ae87306ef6629dc16713250b4718ffe7
(cd duo-attention && $E/bin/pip install -e .)
# Block-Sparse-Attention: built with the image's CUDA 12.9 toolkit and system g++-12, sm_80 only.
# (The README's `conda install nvidia/label/cuda-12.4.0::cuda-toolkit` pulled CUDA 13.5 compiler parts from conda-forge.)
sudo apt-get install -y g++-12
[ -d Block-Sparse-Attention ] || git clone https://github.com/mit-han-lab/Block-Sparse-Attention.git
git -C Block-Sparse-Attention checkout 49d6c39e4dc0303442cda3bb758b3925d4399c49
(
  export CUDA_HOME=/usr/local/cuda-12.9 PATH=/usr/local/cuda-12.9/bin:/usr/bin:/bin:$E/bin CC=/usr/bin/gcc CXX=/usr/bin/g++-12
  unset CFLAGS CXXFLAGS CPPFLAGS LDFLAGS NVCC_PREPEND_FLAGS
  export MAX_JOBS=$(nproc) BLOCK_SPARSE_ATTN_CUDA_ARCHS=80
  cd Block-Sparse-Attention && $E/bin/python setup.py install
)
$E/bin/python -c "import torch, flash_attn, flashinfer, block_sparse_attn, duo_attn.utils; print('IMPORT_OK', torch.__version__)"
# Then (gated model): $E/bin/huggingface-cli login
#   $E/bin/huggingface-cli download meta-llama/Llama-3.1-8B-Instruct --local-dir ~/duo-attention/models/Llama-3.1-8B-Instruct --exclude 'original/*'
