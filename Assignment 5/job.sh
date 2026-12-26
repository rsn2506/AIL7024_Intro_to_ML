#!/usr/bin/env bash
# AIL7024 Assignment 5: every run command in one place.
# Put this file in  Desktop/ML_Assignment_5/  (next to code/, data/, handout/, dcase2023_task2_baseline_ae_share/).
# Usage:  bash job.sh <setup|q1|q2|q3|q4|q5|all>
#   setup = unzip the datasets once.   q2 needs PyTorch, q5 needs PyTorch (+ GPU recommended).
set -e
ROOT="$(cd "$(dirname "$0")" && pwd)"

DCASE_DIR="$ROOT/dcase2023_task2_baseline_ae_share"
SVM_DATA="$ROOT/data/svm"                  # will contain train/ and test/ after setup
GALAXY_DATA="$ROOT/data/DM/galaxy64"       # will exist after setup
FRAUD_CSV="$ROOT/data/creditcard.csv"      # <-- change to wherever you saved the fraud csv

setup() {   # unzip data once (-n = never overwrite)
  unzip -n -q "$ROOT/data/svm/train.zip" -x '__MACOSX/*' -d "$SVM_DATA"
  unzip -n -q "$ROOT/data/svm/test.zip"  -x '__MACOSX/*' -d "$SVM_DATA"
  unzip -n -q "$ROOT/data/DM/galaxy64.zip" -x '__MACOSX/*' -d "$ROOT/data/DM"
  echo "data unzipped"
}

q1() {   # Baum-Welch -> code/baum_welch/outputs/baum_welch/*.png, results.json
  cd "$ROOT/code/baum_welch" && python starter_code.py
}

q2() {   # VQ-VAE anomalous sound detection (network.py must already be copied into the repo, see notes)
  cd "$DCASE_DIR"
  # requirements.txt pins torch==2.6.0+cu118, which plain pip cannot find; install everything else, then torch separately
  grep -v -E '^(torch|torchvision)' requirements.txt > /tmp/req_notorch.txt
  pip install -r /tmp/req_notorch.txt
  python -c "import torch" 2>/dev/null || pip install torch torchvision
  bash data_download_2026dev.sh          # skip if the data is already there
  bash 01_train_2026t2.sh -d
  bash 02a_test_2026t2.sh -d 2>&1 | tee "$ROOT/q2_test_log.txt"    # AUC / pAUC log; also take a screenshot
}

q3() {   # SVM: CVXOPT linear + Gaussian, sklearn linear + Gaussian
  pip install numpy cvxopt scikit-learn pillow matplotlib
  cd "$ROOT/code/svm"
  python svm.py --data "$SVM_DATA" 2>&1 | tee "$ROOT/q3_log.txt"
}

q4() {   # Decision tree, both split criteria
  cd "$ROOT/code"
  python decisionClassify.py --split gini     --dataset "$FRAUD_CSV" 2>&1 | tee "$ROOT/q4_gini_log.txt"
  python decisionClassify.py --split infoGain --dataset "$FRAUD_CSV" 2>&1 | tee "$ROOT/q4_infogain_log.txt"
}

q5() {   # Diffusion -> code/DM/outputs/diffusion/
  cd "$ROOT/code/DM"
  python starter_code.py --part test --data "$GALAXY_DATA"
  python starter_code.py --part 1 --data "$GALAXY_DATA"
  python starter_code.py --part 2 --data "$GALAXY_DATA"
  python starter_code.py --part 3 --data "$GALAXY_DATA"
  python starter_code.py --part 4 --data "$GALAXY_DATA"
}

case "${1:-}" in
  setup) setup ;; q1) q1 ;; q2) q2 ;; q3) q3 ;; q4) q4 ;; q5) q5 ;;
  all) setup; q1; q2; q3; q4; q5 ;;
  *) echo "usage: bash job.sh <setup|q1|q2|q3|q4|q5|all>"; exit 1 ;;
esac
