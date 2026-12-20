import sys

import numpy as np
import pandas as pd
import pytest

from src.models import backtest, baselines


def _serie(n=69, valores=None):
    """Série mensal sintética a partir de jan/2019, no formato da camada processed."""
    if valores is None:
        valores = np.arange(1, n + 1)
    return pd.DataFrame(
        {
            "mes": pd.date_range("2019-01-01", periods=len(valores), freq="MS"),
            "internacoes": np.asarray(valores, dtype=int),
            "dias_leito": np.asarray(valores, dtype=float) * 4,
        }
    )


def _serie_ciclica(n=69):
    """Série que repete exatamente o mesmo ciclo de 12 meses."""
    ciclo = [100 + 10 * i for i in range(12)]
    return _serie(valores=(ciclo * (n // 12 + 1))[:n])


def test_numero_de_folds_com_a_serie_real():
    resultado = backtest.rodar_backtest(_serie(69), "internacoes", baselines.previsao_naive)
    assert len(resultado) == 31


def test_primeiro_fold_treina_ate_dez_2021_e_testa_jan_a_mar_2022():
    resultado = backtest.rodar_backtest(_serie(69), "internacoes", baselines.previsao_naive)
    primeiro = resultado.iloc[0]
    assert primeiro["origem"] == pd.Timestamp("2021-12-01")
    assert primeiro["inicio_teste"] == pd.Timestamp("2022-01-01")
    assert primeiro["fim_teste"] == pd.Timestamp("2022-03-01")


def test_ultimo_fold_termina_no_ultimo_mes_da_serie():
    resultado = backtest.rodar_backtest(_serie(69), "internacoes", baselines.previsao_naive)
    assert resultado.iloc[-1]["fim_teste"] == pd.Timestamp("2024-09-01")


def test_naive_em_serie_crescente_tem_erro_conhecido():
    # Série 1..69: no fold com origem k, o naive prevê k, k, k e o real é k+1, k+2, k+3.
    # Erros absolutos 1, 2 e 3: MAE = 2 em todos os folds.
    resultado = backtest.rodar_backtest(_serie(69), "internacoes", baselines.previsao_naive)
    assert resultado["mae"].tolist() == pytest.approx([2.0] * 31)


def test_sazonal_naive_em_serie_ciclica_tem_erro_zero():
    resultado = backtest.rodar_backtest(
        _serie_ciclica(), "internacoes", baselines.previsao_sazonal_naive
    )
    assert resultado["mae"].tolist() == pytest.approx([0.0] * 31)
    assert resultado["wape"].tolist() == pytest.approx([0.0] * 31)


def test_previsor_so_ve_o_passado():
    tamanhos = []

    def espiao(treino, horizonte):
        tamanhos.append(len(treino))
        return np.full(horizonte, treino[-1])

    backtest.rodar_backtest(_serie(69), "internacoes", espiao)
    assert tamanhos == list(range(36, 67))


def test_previsor_que_altera_o_treino_nao_corrompe_a_serie():
    def destruidor(treino, horizonte):
        treino[:] = 0
        return np.full(horizonte, 1.0)

    serie = _serie(50)
    original = serie.copy()
    backtest.rodar_backtest(serie, "internacoes", destruidor)
    pd.testing.assert_frame_equal(serie, original)


def test_ordena_a_serie_por_mes_antes_de_avaliar():
    embaralhada = _serie(69).sample(frac=1, random_state=0)
    resultado = backtest.rodar_backtest(embaralhada, "internacoes", baselines.previsao_naive)
    assert resultado["mae"].tolist() == pytest.approx([2.0] * 31)


def test_serie_curta_demais_levanta_erro():
    with pytest.raises(ValueError):
        backtest.rodar_backtest(_serie(38), "internacoes", baselines.previsao_naive)


def test_alvo_inexistente_levanta_erro():
    with pytest.raises(KeyError):
        backtest.rodar_backtest(_serie(69), "leitos", baselines.previsao_naive)


def test_previsor_com_tamanho_errado_levanta_erro():
    def errado(treino, horizonte):
        return np.zeros(horizonte + 1)

    with pytest.raises(ValueError):
        backtest.rodar_backtest(_serie(69), "internacoes", errado)


def test_resumir_calcula_medias():
    resultados = pd.DataFrame({"mae": [1.0, 3.0], "wape": [0.1, 0.3]})
    resumo = backtest.resumir(resultados)
    assert resumo["folds"] == 2
    assert resumo["mae_medio"] == pytest.approx(2.0)
    assert resumo["wape_medio"] == pytest.approx(0.2)


def test_comparar_baselines_cobre_todos_os_modelos_e_alvos():
    tabela = backtest.comparar_baselines(_serie_ciclica())
    assert len(tabela) == len(backtest.BASELINES) * len(backtest.ALVOS)
    assert set(tabela["modelo"]) == set(backtest.BASELINES)
    assert set(tabela["alvo"]) == {"internacoes", "dias_leito"}
    sazonal = tabela[tabela["modelo"] == "sazonal_naive"]
    assert sazonal["wape_medio"].tolist() == pytest.approx([0.0, 0.0])


def test_main_le_a_serie_e_grava_o_csv(tmp_path, monkeypatch, capsys):
    _serie_ciclica().to_parquet(tmp_path / "serie_mensal_PR.parquet", index=False)
    monkeypatch.setattr(backtest, "PROCESSED_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["backtest", "--uf", "PR"])

    backtest.main()

    saida = tmp_path / "backtest_baselines_PR.csv"
    assert saida.exists()
    assert "sazonal_naive" in capsys.readouterr().out
    assert len(pd.read_csv(saida)) == len(backtest.BASELINES) * len(backtest.ALVOS)


def test_sazonal_com_tendencia_vence_o_sazonal_naive_em_serie_que_cresce():
    ciclo = [100 + 10 * i for i in range(12)]
    valores = [ciclo[i % 12] * 1.1 ** (i // 12) for i in range(69)]
    serie = _serie(valores=valores)
    sazonal = backtest.rodar_backtest(serie, "dias_leito", baselines.previsao_sazonal_naive)
    com_tendencia = backtest.rodar_backtest(
        serie, "dias_leito", baselines.previsao_sazonal_com_tendencia
    )
    assert com_tendencia["wape"].mean() < sazonal["wape"].mean()