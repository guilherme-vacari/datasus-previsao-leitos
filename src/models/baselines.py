import numpy as np


def _preparar(treino, horizonte: int, minimo: int) -> np.ndarray:
    if horizonte < 1:
        raise ValueError("horizonte precisa ser pelo menos 1")
    treino = np.asarray(treino, dtype=float)
    if treino.ndim != 1:
        raise ValueError("treino precisa ser uma sequência unidimensional")
    if len(treino) < minimo:
        raise ValueError(f"treino precisa ter pelo menos {minimo} pontos, tem {len(treino)}")
    return treino


def previsao_naive(treino, horizonte: int) -> np.ndarray:
    treino = _preparar(treino, horizonte, minimo=1)
    return np.full(horizonte, treino[-1])


def previsao_sazonal_naive(treino, horizonte: int, periodo: int = 12) -> np.ndarray:
    if periodo < 1:
        raise ValueError("periodo precisa ser pelo menos 1")
    treino = _preparar(treino, horizonte, minimo=periodo)
    ultimo_ciclo = treino[-periodo:]
    return ultimo_ciclo[np.arange(horizonte) % periodo]