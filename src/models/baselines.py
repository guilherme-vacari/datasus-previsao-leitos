import numpy as np


def _preparar(treino, horizonte: int, minimo: int) -> np.ndarray:
    """Converte o treino para array de float e valida os argumentos."""
    if horizonte < 1:
        raise ValueError("horizonte precisa ser pelo menos 1")
    treino = np.asarray(treino, dtype=float)
    if treino.ndim != 1:
        raise ValueError("treino precisa ser uma sequência unidimensional")
    if len(treino) < minimo:
        raise ValueError(f"treino precisa ter pelo menos {minimo} pontos, tem {len(treino)}")
    return treino


def previsao_naive(treino, horizonte: int) -> np.ndarray:
    """Repete o último valor observado `horizonte` vezes."""
    treino = _preparar(treino, horizonte, minimo=1)
    return np.full(horizonte, treino[-1])


def previsao_sazonal_naive(treino, horizonte: int, periodo: int = 12) -> np.ndarray:
    """Cada passo repete o valor do mesmo ponto do ciclo anterior."""
    if periodo < 1:
        raise ValueError("periodo precisa ser pelo menos 1")
    treino = _preparar(treino, horizonte, minimo=periodo)
    ultimo_ciclo = treino[-periodo:]
    return ultimo_ciclo[np.arange(horizonte) % periodo]


def previsao_sazonal_com_tendencia(treino, horizonte: int, periodo: int = 12) -> np.ndarray:
    """Sazonal naive corrigido pelo crescimento entre os dois últimos ciclos.

    O fator é a soma dos últimos `periodo` pontos dividida pela soma dos `periodo`
    pontos anteriores. Cada previsão é o valor do mesmo ponto do último ciclo vezes
    esse fator, o que desloca o nível do ano anterior para o nível atual.
    """
    if periodo < 1:
        raise ValueError("periodo precisa ser pelo menos 1")
    treino = _preparar(treino, horizonte, minimo=2 * periodo)
    recente = treino[-periodo:]
    anterior = treino[-2 * periodo : -periodo]
    if anterior.sum() == 0:
        raise ValueError("soma do ciclo anterior é zero: fator de crescimento indefinido")
    fator = recente.sum() / anterior.sum()
    return recente[np.arange(horizonte) % periodo] * fator