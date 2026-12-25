"""Ten weeks in the life of a model. From week 6 on, the measuring device is slightly off.

The data is the breast cancer data set that comes with scikit-learn: measurements of cells
under a microscope, and whether the tumour was benign or malignant.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from drift import check, verdict

COLUMNS = ["mean radius", "mean texture", "mean smoothness", "mean concavity", "mean symmetry"]
WEEKS, PATIENTS_PER_WEEK = 10, 200
FIRST_BAD_WEEK = 6
ERROR = 1.15  # from then on the radius is measured 15 % too large


def prepare():
    """Returns a trained model, the data it was trained on, and data it has never seen."""
    data = load_breast_cancer()
    wanted = [list(data.feature_names).index(name) for name in COLUMNS]
    x_train, x_new, y_train, y_new = train_test_split(
        data.data[:, wanted], data.target,
        test_size=0.5, random_state=0, stratify=data.target)
    model = make_pipeline(StandardScaler(), LogisticRegression()).fit(x_train, y_train)
    return model, x_train, x_new, y_new


def run(seed: int = 0) -> list[dict]:
    model, x_train, x_new, y_new = prepare()
    rng = np.random.default_rng(seed)
    weeks = []
    for week in range(1, WEEKS + 1):
        # Drawn with replacement, because the data set is too small for ten separate weeks.
        chosen = rng.integers(0, len(x_new), PATIENTS_PER_WEEK)
        x, y = x_new[chosen].copy(), y_new[chosen]
        if week >= FIRST_BAD_WEEK:
            x[:, COLUMNS.index("mean radius")] *= ERROR
        values = check(x_train, x, COLUMNS)
        weeks.append({"week": week, "verdict": verdict(values), "column": next(iter(values)),
                      "psi": next(iter(values.values())), "accuracy": model.score(x, y)})
    return weeks


def main() -> None:
    print("week  verdict  biggest change          PSI   accuracy (known only later)")
    for row in run():
        print(f"{row['week']:4}  {row['verdict']:7}  {row['column']:20} {row['psi']:6.2f}   {row['accuracy']:.1%}")


if __name__ == "__main__":
    main()
