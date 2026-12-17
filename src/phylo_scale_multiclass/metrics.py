import numpy as np
from sklearn.metrics import (roc_auc_score, average_precision_score, accuracy_score,
                             f1_score, matthews_corrcoef, precision_recall_fscore_support,
                             confusion_matrix)

CLASS_NAMES = ['ASD', 'CRC', 'HC', 'IBD', 'IBS']

def multiclass_metrics(y, probability):
    y = np.asarray(y, dtype=np.int64)
    p = np.asarray(probability, dtype=np.float64)
    if p.shape != (len(y), 5) or not np.isfinite(p).all() or (p < 0).any():
        raise ValueError('Expected finite nonnegative probabilities with shape [N,5].')
    if not np.allclose(p.sum(axis=1), 1, atol=1e-6):
        raise ValueError('Probability rows do not sum to one.')
    if set(y) != set(range(5)):
        raise ValueError('Evaluation split must contain all five classes.')
    # Normalize roundoff only for sklearn's float64 probability-sum check.
    p = p / p.sum(axis=1, keepdims=True)
    pred = p.argmax(axis=1)
    one_hot = np.eye(5)[y]
    precision, recall, f1, support = precision_recall_fscore_support(y, pred, labels=range(5), zero_division=0)
    result = {'macro_ovr_auc': float(roc_auc_score(y, p, multi_class='ovr', average='macro', labels=range(5))),
              'macro_average_precision': float(average_precision_score(one_hot, p, average='macro')),
              'macro_f1': float(f1_score(y, pred, average='macro', labels=range(5), zero_division=0)),
              'accuracy': float(accuracy_score(y, pred)), 'mcc': float(matthews_corrcoef(y, pred))}
    for k, name in enumerate(CLASS_NAMES):
        result.update({f'{name}_precision': float(precision[k]), f'{name}_recall': float(recall[k]),
                       f'{name}_f1': float(f1[k]), f'{name}_support': int(support[k]),
                       f'{name}_ovr_auc': float(roc_auc_score(y == k, p[:, k]))})
    return result

def confusion(y, probability):
    return confusion_matrix(y, np.asarray(probability).argmax(axis=1), labels=range(5))
