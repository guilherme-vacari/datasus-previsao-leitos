import argparse
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from src.features.validate import validar_serie
from src.models import backtest, estatisticos

RAIZ = Path(__file__).resolve().parents[2]
PROCESSED_DIR = RAIZ / "data" / "processed"
EXPERIMENTO = "previsao-leitos-PR"
TRACKING_URI = f"sqlite:///{(RAIZ / 'mlflow.db').as_posix()}"
ARTIFACT_DIR = RAIZ / "mlartifacts"


def configurar(
    tracking_uri: str = TRACKING_URI,
    artifact_dir: Path = ARTIFACT_DIR,
    experimento: str = EXPERIMENTO,
) -> None:

    if MlflowClient(tracking_uri).get_experiment_by_name(experimento) is None:
        MlflowClient(tracking_uri).create_experiment(
            experimento, artifact_location=Path(artifact_dir).resolve().as_uri()
        )
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experimento)


def registrar_backtest(
    serie: pd.DataFrame,
    alvo: str,
    nome_modelo: str,
    previsor: backtest.Previsor,
    params_extra: dict | None = None,
    tracking_uri: str = TRACKING_URI,
    artifact_dir: Path = ARTIFACT_DIR,
) -> str:

    configurar(tracking_uri, artifact_dir)
    resultados = backtest.rodar_backtest(serie, alvo, previsor)
    resumo = backtest.resumir(resultados)
    por_ano = resultados.groupby(resultados["inicio_teste"].dt.year)["wape"].mean()

    params = {
        "modelo": nome_modelo,
        "alvo": alvo,
        "horizonte": backtest.HORIZONTE,
        "treino_minimo": backtest.TREINO_MINIMO,
        "n_meses_serie": len(serie),
        **(params_extra or {}),
    }
    metricas = {"wape_medio": resumo["wape_medio"], "mae_medio": resumo["mae_medio"]}
    metricas.update({f"wape_{ano}": float(valor) for ano, valor in por_ano.items()})

    with mlflow.start_run(run_name=f"{nome_modelo}-{alvo}") as run:
        mlflow.log_params(params)
        mlflow.log_metrics(metricas)
        with tempfile.TemporaryDirectory() as pasta:
            caminho = Path(pasta) / "folds.csv"
            resultados.to_csv(caminho, index=False)
            mlflow.log_artifact(str(caminho))
    return run.info.run_id


def registrar_modelos(
    serie: pd.DataFrame,
    modelos: dict[str, backtest.Previsor],
    params_por_modelo: dict[str, dict] | None = None,
    tracking_uri: str = TRACKING_URI,
    artifact_dir: Path = ARTIFACT_DIR,
) -> pd.DataFrame:
  
    params_por_modelo = params_por_modelo or {}
    linhas = []
    for alvo in backtest.ALVOS:
        for nome, previsor in modelos.items():
            run_id = registrar_backtest(
                serie,
                alvo,
                nome,
                previsor,
                params_extra=params_por_modelo.get(nome),
                tracking_uri=tracking_uri,
                artifact_dir=artifact_dir,
            )
            linhas.append({"modelo": nome, "alvo": alvo, "run_id": run_id})
    return pd.DataFrame(linhas)


def registrar_baselines(
    serie: pd.DataFrame,
    tracking_uri: str = TRACKING_URI,
    artifact_dir: Path = ARTIFACT_DIR,
) -> pd.DataFrame:
    """Registra uma run para cada baseline e cada alvo."""
    return registrar_modelos(
        serie,
        backtest.BASELINES,
        params_por_modelo={nome: {"familia": "baseline"} for nome in backtest.BASELINES},
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
    )


def registrar_estatisticos(
    serie: pd.DataFrame,
    tracking_uri: str = TRACKING_URI,
    artifact_dir: Path = ARTIFACT_DIR,
) -> pd.DataFrame:
    """Registra uma run para cada modelo estatístico e cada alvo."""
    return registrar_modelos(
        serie,
        estatisticos.MODELOS,
        params_por_modelo=estatisticos.PARAMS,
        tracking_uri=tracking_uri,
        artifact_dir=artifact_dir,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Registra os backtests no MLflow.")
    parser.add_argument("--uf", default="PR")
    parser.add_argument(
        "--grupo", choices=["baselines", "estatisticos", "todos"], default="todos"
    )
    args = parser.parse_args()

    serie = validar_serie(pd.read_parquet(PROCESSED_DIR / f"serie_mensal_{args.uf}.parquet"))
    runs = pd.concat(
        [
            executar(serie)
            for grupo, executar in [
                ("baselines", registrar_baselines),
                ("estatisticos", registrar_estatisticos),
            ]
            if args.grupo in (grupo, "todos")
        ],
        ignore_index=True,
    )
    print(f"{len(runs)} runs registradas no experimento '{EXPERIMENTO}'.")
    print("Para ver: mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000")


if __name__ == "__main__":
    main()