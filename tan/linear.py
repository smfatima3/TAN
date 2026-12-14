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
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=100000,
                                 sublinear_tf=True)
    train = vectorizer.fit_transform(r["text"] for r in rows["train"])
    model = OneVsRestClassifier(LinearSVC(C=1.0, dual=True, random_state=0, max_iter=3000))
    model.fit(train, targets(rows["train"], args.task))

    def evaluate(split):
        x = vectorizer.transform(r["text"] for r in rows[split])
        return targets(rows[split], args.task), model.decision_function(x)

    grid = [x / 10 for x in range(-9, 2)] if args.task == "goemotions" else [None]
    val = select_on_validation(*evaluate("validation"), grid)
    report = {"task": args.task, "source": manifest, "model": "tfidf_linear_svc",
              "sklearn": sklearn.__version__, "features": train.shape[1],
              "validation_grid": grid, "validation": val}
    if args.test:
        report["test"] = score(*evaluate("test"), val["threshold"])
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
