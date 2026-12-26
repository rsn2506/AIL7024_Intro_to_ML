"""Shared settings. Every model in this assignment uses exactly these values."""
import os

# ---- paths ----
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# Layout: Assignment 4/code/neural_network/  (ROOT)   and   Assignment 4/data/neural_network/
DATA_DIR = os.path.abspath(os.path.join(ROOT, "..", "..", "data", "neural_network"))
FASHION_DIR = os.path.join(DATA_DIR, "archive")   # created by unzipping archive.zip (unzip archive.zip -d archive)
CHECKPOINT_DIR = os.path.join(ROOT, "checkpoints")
RESULTS_DIR = os.path.join(ROOT, "results")

# ---- data ----
SPLIT_SEED = 42          # fixes the 8:2 train/val split (do not change)
VAL_FRACTION = 0.2

# ---- model ----
HIDDEN_SIZES = [512, 256]   # network is 784 -> 512 -> 256 -> n_classes

# ---- training (same for the NumPy model and the sklearn model) ----
SEED = 42                # controls weight init and batch order; change it to see variance
LR = 0.01                # constant learning rate
MOMENTUM = 0.9
BATCH_SIZE = 128
EPOCHS = 20
# No regularisation (alpha = 0), no dropout, no learning-rate schedule.

# ---- Part B (synthetic regression) ----
B_DEGREE = 6             # target f(t) = T_6(t), the degree-6 Chebyshev polynomial
B_INPUTS = 10            # number of inputs in B2 (B1 has 1)
B_TRAIN, B_TEST = 20000, 5000
B_WIDTHS = [4, 8, 16, 32]   # networks n -> H -> H -> 1, same LR / MOMENTUM / BATCH_SIZE as above
B_EPOCHS = 200
