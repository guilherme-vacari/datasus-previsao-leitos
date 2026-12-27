import numpy as np
import pytest

from src.models import backtest, estatisticos

CICLO = np.array([0, -3, 4, 2, 6, -2, 1, 5, 0, -4, -8, -12], dtype=float) * 100


def _serie_deterministica(n=48):
    """Nível 5000 com tendência de 5 por mês e um ciclo anual fixo, sem ruído."""
    t = np.arange(n)
    return 5000 + 5 * t + CICLO[t % 12]


@pytest.mark.parametrize("nome", list(estatisticos.MODELOS))
def test_acerta_de_perto_uma_serie_sem_ruido(nome):
    completa = _serie_deterministica(51)
    previsto = estatisticos.MODELOS[nome](completa[:48], 3)
    erro_relativo = np.abs(previsto - completa[48:]).sum() / completa[48:].sum()
    assert erro_relativo < 0.03


@pytest.mark.parametrize("nome", list(estatisticos.MODELOS))
def test_devolve_array_finito_do_tamanho_do_horizonte(nome):
    previsto = estatisticos.MODELOS[nome](_serie_deterministica(40), 5)
    assert isinstance(previsto, np.ndarray)
    assert previsto.shape == (5,)
    assert np.isfinite(previsto).all()


def test_treino_curto_demais_levanta_erro():
    with pytest.raises(ValueError):
        estatisticos.previsao_holt_winters(_serie_deterministica(20), horizonte=3)


def test_horizonte_invalido_levanta_erro():
    with pytest.raises(ValueError):
        estatisticos.previsao_holt_winters(_serie_deterministica(36), horizonte=0)


def test_sazonalidade_invalida_levanta_erro():
    with pytest.raises(ValueError):
        estatisticos.previsao_holt_winters(
            _serie_deterministica(36), horizonte=3, sazonalidade="exp"
        )


def test_nao_altera_o_treino_original():
    treino = _serie_deterministica(36)
    copia = treino.copy()
    estatisticos.previsao_holt_winters(treino, horizonte=3)
    np.testing.assert_array_equal(treino, copia)


def test_cada_modelo_tem_parametros_para_o_registro():
    assert set(estatisticos.PARAMS) == set(estatisticos.MODELOS)


def test_funciona_dentro_do_backtest():
    import pandas as pd

    valores = _serie_deterministica(48)
    serie = pd.DataFrame(
        {
            "mes": pd.date_range("2019-01-01", periods=48, freq="MS"),
            "internacoes": valores.astype(int),
            "dias_leito": valores * 4,
        }
    )
    resultado = backtest.rodar_backtest(
        serie, "internacoes", estatisticos.MODELOS["hw_amortecido"]
    )
    assert len(resultado) == 48 - backtest.TREINO_MINIMO - backtest.HORIZONTE + 1
    assert resultado["wape"].mean() < 0.05