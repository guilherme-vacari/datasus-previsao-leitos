import mlflow
import numpy as np
import pandas as pd
import pytest

from src.models import backtest, baselines, tracking


def _serie(n=69):
    ciclo = [100 + 10 * i for i in range(12)]
    valores = [ciclo[i % 12] * 1.05 ** (i // 12) for i in range(n)]
    return pd.DataFrame(
        {
            "mes": pd.date_range("2019-01-01", periods=n, freq="MS"),
            "internacoes": np.asarray(valores, dtype=int),
            "dias_leito": np.asarray(valores, dtype=float) * 4,
        }
    )


@pytest.fixture
def ambiente(tmp_path):

    return {
        "tracking_uri": f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}",
        "artifact_dir": tmp_path / "artefatos",
    }


def test_registrar_backtest_grava_params_metricas_e_artefato(ambiente):
    serie = _serie()
    run_id = tracking.registrar_backtest(
        serie, "internacoes", "naive", baselines.previsao_naive, **ambiente
    )

    client = mlflow.MlflowClient(ambiente["tracking_uri"])
    run = client.get_run(run_id)
    esperado = backtest.resumir(
        backtest.rodar_backtest(serie, "internacoes", baselines.previsao_naive)
    )

    assert run.data.params["modelo"] == "naive"
    assert run.data.params["alvo"] == "internacoes"
    assert run.data.params["horizonte"] == str(backtest.HORIZONTE)
    assert run.data.metrics["wape_medio"] == pytest.approx(esperado["wape_medio"])
    assert run.data.metrics["mae_medio"] == pytest.approx(esperado["mae_medio"])
    assert {"wape_2022", "wape_2023", "wape_2024"} <= set(run.data.metrics)
    assert "folds.csv" in [a.path for a in client.list_artifacts(run_id)]


def test_params_extra_sao_registrados(ambiente):
    run_id = tracking.registrar_backtest(
        _serie(),
        "dias_leito",
        "naive",
        baselines.previsao_naive,
        params_extra={"treino_inicio": "2019-01"},
        **ambiente,
    )
    run = mlflow.MlflowClient(ambiente["tracking_uri"]).get_run(run_id)
    assert run.data.params["treino_inicio"] == "2019-01"


def test_registrar_baselines_cria_uma_run_por_modelo_e_alvo(ambiente):
    runs = tracking.registrar_baselines(_serie(), **ambiente)
    assert len(runs) == len(backtest.BASELINES) * len(backtest.ALVOS)
    assert runs["run_id"].nunique() == len(runs)

    client = mlflow.MlflowClient(ambiente["tracking_uri"])
    experimento = client.get_experiment_by_name(tracking.EXPERIMENTO)
    assert len(client.search_runs([experimento.experiment_id])) == len(runs)


def test_artefatos_ficam_na_pasta_configurada(ambiente):
    tracking.registrar_backtest(
        _serie(), "internacoes", "naive", baselines.previsao_naive, **ambiente
    )
    assert any(ambiente["artifact_dir"].rglob("folds.csv"))


def test_registrar_estatisticos_grava_a_familia_e_a_configuracao(ambiente):
    from src.models import estatisticos

    runs = tracking.registrar_estatisticos(_serie(), **ambiente)
    assert len(runs) == len(estatisticos.MODELOS) * len(backtest.ALVOS)

    client = mlflow.MlflowClient(ambiente["tracking_uri"])
    amortecido = runs[(runs["modelo"] == "hw_amortecido") & (runs["alvo"] == "internacoes")]
    params = client.get_run(amortecido["run_id"].iloc[0]).data.params
    assert params["familia"] == "holt_winters"
    assert params["amortecida"] == "True"
    assert params["sazonalidade"] == "add"