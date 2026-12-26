"""Image-grid plot used by run_part_a.py (students do not edit this)."""
import numpy as np

from data import to_image


def save_prediction_grid(data, predictors, path, seed, n_images=5):
    """Saves a picture of `n_images` random test images with the true class and what each model predicted.
    data: the dict from get_task(...).   predictors: {"model name": function(X) -> predicted classes}."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.random.default_rng(seed).choice(len(data["y_test"]), n_images, replace=False)
    X, y = data["X_test"][idx], data["y_test"][idx]
    names = data["class_names"]
    preds = {name: predict(X) for name, predict in predictors.items()}

    fig, axes = plt.subplots(1, n_images, figsize=(2.4 * n_images, 2.1 + 0.3 * len(preds)))
    for j, ax in enumerate(axes):
        ax.imshow(to_image(X[j], data["mean"], data["std"]), cmap="gray", vmin=0, vmax=255)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"true: {names[y[j]]}", fontsize=10)
        ax.set_xlabel("\n".join(f"{'✓' if preds[m][j] == y[j] else '✗'} {m}: {names[preds[m][j]]}" for m in preds),
                      fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
