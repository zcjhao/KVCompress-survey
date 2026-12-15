#!/usr/bin/env bash
# Official DuoAttention env, following the README "Training and Evaluation Environment".
set -exo pipefail
cd ~
if [ ! -d ~/miniforge3 ]; then
  wget -q https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh -O mf.sh
  bash mf.sh -b -p ~/miniforge3
fi
source ~/miniforge3/etc/profile.d/conda.sh
conda create -yn duo python=3.10 || true
conda activate duo
conda install -y git
conda install -y nvidia/label/cuda-12.4.0::cuda-toolkit
conda install -y nvidia/label/cuda-12.4.0::cuda-cudart-dev
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 --index-url https://download.pytorch.org/whl/cu124
pip install transformers==4.45.2 accelerate sentencepiece datasets wandb zstandard matplotlib huggingface_hub==0.25.2
pip install tensor_parallel==2.0.0
pip install ninja packaging
pip install https://github.com/Dao-AILab/flash-attention/releases/download/v2.6.3/flash_attn-2.6.3+cu123torch2.4cxx11abiFALSE-cp310-cp310-linux_x86_64.whl
pip install seaborn rouge_score einops pandas
pip install flashinfer -i https://flashinfer.ai/whl/cu121/torch2.4/
[ -d duo-attention ] || git clone https://github.com/mit-han-lab/duo-attention.git
cd duo-attention && pip install -e . && cd ~
[ -d Block-Sparse-Attention ] || git clone https://github.com/mit-han-lab/Block-Sparse-Attention.git
cd Block-Sparse-Attention
export CUDA_HOME=$CONDA_PREFIX
export MAX_JOBS=$(nproc)
export BLOCK_SPARSE_ATTN_CUDA_ARCHS=80   # A100 only, to shorten the build
python setup.py install
cd ~
python -c "import torch, flash_attn, flashinfer, block_sparse_attn, duo_attn; print('IMPORT_OK', torch.__version__, torch.cuda.is_available())"
echo SETUP_DONE
