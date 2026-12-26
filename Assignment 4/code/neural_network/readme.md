# Assignment 4: Neural networks from scratch on Fashion-MNIST, and polynomials vs networks

You only edit two files: `implement/part_a.py` and `implement/part_b.py`.
Everything in `helper/` is provided as additional code for part_a.py and part_b.py; DO NOT CHANGE IT.

Please read the docstring of each function: it tells you the shapes and the formulas.

## Setup
Python 3 with `numpy`, `scikit-learn` and `matplotlib`.

Please use the following commands to set up the environment:
```
conda create -n ml_a4
conda activate ml_a4
conda install numpy scikit-learn matplotlib
```

The folders are laid out as

```
Assignment 4/
├── code/neural_network/    # this folder (helper/, implement/): run all commands from here
└── data/neural_network/    # archive.zip (Fashion-MNIST)
```

Unzip the dataset once, which creates `archive/` next to the zip file:
`cd "Assignment 4/data/neural_network" && unzip archive.zip -d archive`

## What you implement
- `implement/part_a.py`: a 3-layer neural network in NumPy (initialisation, forward,
  loss, backward, SGD with momentum) and an sklearn `MLPClassifier` with matching settings.
  Both are trained on all 10 Fashion-MNIST classes and their accuracies should be similar.
- `implement/part_b.py`: polynomial regression and your Part A network (with a squared-error loss) on
  synthetic data, f(t) = T_6(t) (degree-6 Chebyshev polynomial), with 1 input (B1) and hidden inside
  10 inputs (B2). The data comes from `helper/synthetic.py`.

## Run
```
python helper/data.py            # (optional) check the data loads
python helper/run_part_a.py      # Part A: trains the NumPy and sklearn models
python helper/run_part_b.py      # Part B: polynomial vs network, 1 and 10 inputs (~1-2 min)
```
Use `--seed N` to try a different random seed.
Hyperparameters are in `helper/config.py`.

Please use the json files in the results/ folder to make the train/val plots.
