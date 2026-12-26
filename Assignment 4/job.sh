#!/bin/bash
# -------
# Runs every assignment component in order and creates all outputs.
# All output directories are created beforehand (mkdir -p), so individual scripts don't fail on a
# missing folder.
#
# Usage:  bash job.sh        (run from the ML_Assignment_4/ folder)
set -e
cd "$(dirname "$0")"

# ---- output directories ----
mkdir -p outputs/vae outputs/em outputs/ppca outputs/neural_network

# ---- unzip datasets once (skipped if already unzipped) ----
[ -d data/neural_network/archive ] || (cd data/neural_network && unzip -q archive.zip -d archive)
[ -d data/vae_mnist/train ]       || (cd data/vae_mnist && unzip -q mnist_hindi_dataset.zip)

echo "=== Q1: Running VAE ==="
python code/vae/vae.py --mode train \
    --dataset_path data/vae_mnist \
    --model_save_path outputs/vae/model.pth
python code/vae/vae.py --mode inference \
    --dataset_path data/vae_mnist \
    --model_path outputs/vae/model.pt \
    --output_path outputs/vae/final.csv

echo "=== Q2: Running EM with missing data ==="
python code/em/emSynthetic.py                      # saves the GIFs and prints the ARI -> outputs/em/

echo "=== Q3: Running Neural Networks ==="
(
  cd code/neural_network
  python helper/run_part_a.py                      # Part A: NumPy vs sklearn on Fashion-MNIST
  python helper/run_part_b.py                      # Part B: polynomial vs network
)
# the helper scripts write into code/neural_network/{results,checkpoints}: move them to outputs/
cp code/neural_network/results/* outputs/neural_network/
rm -rf code/neural_network/results code/neural_network/checkpoints

echo "=== Q4: Running Probabilistic PCA ==="
python code/ppca/ppca.py --data data/ppca/galaxy10_decals.npz --out outputs/ppca

echo "=== All components finished. Check the outputs/ directory. ==="
