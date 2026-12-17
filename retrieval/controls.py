"""Additional feature controls for separating lexical cues from learned interactions."""
import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from study import metrics


def run(data, out, extended_scores=None):
    """Pointwise, no graph. Identical candidates and evaluation metrics."""
    dest = Path(out)
    dest.mkdir(exist_ok=True, parents=True)
    train = data['train']
    x = np.concatenate([r[0] for r in train])
    y = np.concatenate([r[1] for r in train])
    settings = dict(random_state=42, max_iter=100, learning_rate=.1, max_leaf_nodes=15,
                    early_stopping=False, l2_regularization=1.)
    for width in (8, 10):
        clf = HistGradientBoostingClassifier(**settings).fit(x[:, :width], y)
        for split, rows in data.items():
            if split == 'train':
                continue
            sizes = np.cumsum([len(r[1]) for r in rows])
            X = np.concatenate([r[0] for r in rows])
            predictions = np.split(clf.decision_function(X[:, :width]), sizes[:-1])
            score, _ = metrics(rows, predictions, extended=True)
            if extended_scores is not None:
                extended_scores[split]['tree'+str(width)]['fixed']=score
            score=score[:,:5]
            print('Tree', width, split, score.mean(0), flush=True)
            np.save(dest / f'{split}-tree{width}.npy', score)
