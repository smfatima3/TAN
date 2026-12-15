"""Independent full-text TF-IDF + one-vs-rest linear SVM control."""
import argparse
import json
from pathlib import Path

import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import LinearSVC

from .data import load, SOURCES
from .metrics import targets, score, select_on_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("task", choices=SOURCES)
    parser.add_argument("--cache", type=Path, default=Path(".cache"))
    parser.add_argument("--test", action="store_true", help="Also evaluate the frozen model on test")
    args = parser.parse_args()
    rows, manifest = load(args.task, args.cache)
    print(json.dumps(evaluate(args.task, rows, manifest, args.test), indent=2))


def evaluate(task, rows, manifest, test=False):
    """Fit on the supplied train split. The notebook declares any smoke subsets."""
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                                 sublinear_tf=True)
    train = vectorizer.fit_transform(r["text"] for r in rows["train"])
    model = OneVsRestClassifier(LinearSVC(C=1.0, dual=True, random_state=0, max_iter=3000))
    model.fit(train, targets(rows["train"], task))

    def evaluate_split(split):
        x = vectorizer.transform(r["text"] for r in rows[split])
        return targets(rows[split], task), model.decision_function(x)

    grid = [x / 10 for x in range(-9, 2)] if task == "goemotions" else [None]
    val = select_on_validation(*evaluate_split("validation"), grid)
    report = {"task": task, "source": manifest, "model": "tfidf_linear_svc",
              "train_rows": len(rows["train"]),
              "sklearn": sklearn.__version__, "features": train.shape[1],
              "validation_grid": grid, "validation": val}
    if test:
        report["test"] = score(*evaluate_split("test"), val["threshold"])
    return report


if __name__ == "__main__":
    main()
