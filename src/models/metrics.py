import numpy as np


def _preparar(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"y_true e y_pred precisam ter o mesmo tamanho: {y_true.shape} vs {y_pred.shape}"
        )
    if y_true.size == 0:
        raise ValueError("y_true e y_pred não podem ser vazios")
    return y_true, y_pred


def mae(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    return float(np.mean(np.abs(y_true - y_pred)))



def wape(y_true, y_pred) -> float:
    y_true, y_pred = _preparar(y_true, y_pred)
    total_real = np.sum(np.abs(y_true))
    if total_real == 0:
        raise ValueError("WAPE indefinido: a soma dos valores reais é zero")
    return float(np.sum(np.abs(y_true - y_pred)) / total_real)
