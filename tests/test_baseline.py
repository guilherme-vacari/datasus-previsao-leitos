import numpy as np
import pandas as pd
import pytest

from src.models import baselines


def test_naive_repete_o_ultimo_valor():
    resultado = baselines.previsao_naive([10, 20, 30], horizonte=3)
    np.testing.assert_array_equal(resultado, [30, 30, 30])


def test_sazonal_com_horizonte_menor_que_o_periodo():
    treino = [1, 2, 3, 4, 5, 6, 7, 8]
    resultado = baselines.previsao_sazonal_naive(treino, horizonte=3, periodo=4)
    np.testing.assert_array_equal(resultado, [5, 6, 7])


def test_sazonal_com_horizonte_maior_que_o_periodo():
    treino = [1, 2, 3, 4, 5, 6, 7, 8]
    resultado = baselines.previsao_sazonal_naive(treino, horizonte=6, periodo=4)
    np.testing.assert_array_equal(resultado, [5, 6, 7, 8, 5, 6])


def test_sazonal_com_treino_curto_demais_levanta_erro():
    with pytest.raises(ValueError):
        baselines.previsao_sazonal_naive([1, 2, 3], horizonte=2, periodo=4)


def test_horizonte_invalido_levanta_erro():
    with pytest.raises(ValueError):
        baselines.previsao_naive([1, 2, 3], horizonte=0)
    with pytest.raises(ValueError):
        baselines.previsao_sazonal_naive([1, 2, 3, 4], horizonte=0, periodo=2)


def test_aceita_series_do_pandas_e_devolve_array():
    treino = pd.Series([1, 2, 3, 4])
    resultado = baselines.previsao_naive(treino, horizonte=2)
    assert isinstance(resultado, np.ndarray)
    np.testing.assert_array_equal(resultado, [4, 4])


def test_nao_altera_o_treino_original():
    treino = [1, 2, 3, 4, 5, 6, 7, 8]
    baselines.previsao_sazonal_naive(treino, horizonte=3, periodo=4)
    assert treino == [1, 2, 3, 4, 5, 6, 7, 8]