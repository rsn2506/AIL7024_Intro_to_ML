You only edit one file: `svm.py`. Fill in every function marked `TODO`; do not change their names,
arguments or return values (the autograder imports `svm.py` and calls them directly).

Please read the docstring at the top of the file and of each function: they fix the label convention
(0 = residential, 1 = industrial), the support-vector threshold `SV_TOL`, how to compute the intercept `b`, and the
attributes `fit` must set (`alpha`, `sv_idx`, `b`, and `w` for the linear kernel).

## Setup
Python 3 with `numpy`, `cvxopt`, `scikit-learn`, `pillow` and `matplotlib`.

```
conda create -n ml_a5 -c conda-forge python=3.12 numpy cvxopt scikit-learn pillow matplotlib
conda activate ml_a5
```

## What you implement (all in `svm.py`)
- `load_images`: read the 64x64 satellite tiles, resize to 32x32, flatten to 3072 values and scale to [0, 1].
- `kernel_matrix`: linear and Gaussian kernel matrices, without Python loops over examples.
- `SupportVectorMachine.fit`: the soft-margin dual problem solved with `cvxopt.solvers.qp`,
  then `alpha`, the support vectors, `b` (and `w` for the linear kernel).
- `SupportVectorMachine.decision_function` and `predict`.
- `train_sklearn`: the same SVMs with `sklearn.svm.SVC` (LIBSVM).

## Run
```
python svm.py                      # all parts; prints the numbers for the report, plots go to outputs/
python svm.py --data /path/to/svm  # if the data folder is somewhere else (it must contain train/ and test/)
```
Training on the full data takes a few seconds per CVXOPT solve.