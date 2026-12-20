import argparse
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from src.features.validate import validar_serie
from src.models import baselines, metrics

TREINO_MINIMO = 36
HORIZONTE = 3
ALVOS = ("internacoes", "dias_leito")
RAIZ = Path(__file__).resolve().parents[2]
PROCESSED_DIR = RAIZ / "data" / "processed"

# Um previsor recebe só o treino (array) e o horizonte, e devolve o array previsto.
Previsor = Callable[[np.ndarray, int], np.ndarray]

BASELINES: dict[str, Previsor] = {
    "naive": baselines.previsao_naive,
    "sazonal_naive": baselines.previsao_sazonal_naive,
    "sazonal_com_tendencia": baselines.previsao_sazonal_com_tendencia,
}


def rodar_backtest(
    serie: pd.DataFrame,
    alvo: str,
    previsor: Previsor,
    treino_minimo: int = TREINO_MINIMO,
    horizonte: int = HORIZONTE,
) -> pd.DataFrame:
    """Avalia um previsor com janela expansiva (rolling origin).

    Em cada fold, o previsor vê só os meses até a origem e prevê os próximos
    `horizonte` meses, que são comparados com o valor real. Devolve uma linha por fold.
    """
    if alvo not in serie.columns:
        raise KeyError(f"coluna '{alvo}' não existe na série")
    serie = serie.sort_values("mes").reset_index(drop=True)
    n = len(serie)
    if n < treino_minimo + horizonte:
        raise ValueError(
            f"série com {n} meses é curta demais para treino_minimo={treino_minimo} "
            f"e horizonte={horizonte}"
        )

    valores = serie[alvo].to_numpy(dtype=float)
    meses = serie["mes"]
    linhas = []
    for fim_treino in range(treino_minimo, n - horizonte + 1):
        treino = valores[:fim_treino].copy()
        real = valores[fim_treino : fim_treino + horizonte]
        previsto = previsor(treino, horizonte)
        linhas.append(
            {
                "origem": meses.iloc[fim_treino - 1],
                "inicio_teste": meses.iloc[fim_treino],
                "fim_teste": meses.iloc[fim_treino + horizonte - 1],
                "mae": metrics.mae(real, previsto),
                "wape": metrics.wape(real, previsto),
            }
        )
    return pd.DataFrame(linhas)


def resumir(resultados: pd.DataFrame) -> dict:
    """Resume os folds: quantidade, MAE médio e WAPE médio."""
    return {
        "folds": len(resultados),
        "mae_medio": float(resultados["mae"].mean()),
        "wape_medio": float(resultados["wape"].mean()),
    }


def comparar_baselines(serie: pd.DataFrame) -> pd.DataFrame:
    """Roda todos os baselines em todos os alvos e junta o resumo numa tabela."""
    linhas = []
    for alvo in ALVOS:
        for nome, previsor in BASELINES.items():
            resumo = resumir(rodar_backtest(serie, alvo, previsor))
            linhas.append({"modelo": nome, "alvo": alvo, **resumo})
    return pd.DataFrame(linhas)


def main() -> None:
    parser = argparse.ArgumentParser(description="Backtest dos baselines na série mensal.")
    parser.add_argument("--uf", default="PR")
    args = parser.parse_args()

    entrada = PROCESSED_DIR / f"serie_mensal_{args.uf}.parquet"
    serie = validar_serie(pd.read_parquet(entrada))
    tabela = comparar_baselines(serie)

    saida = PROCESSED_DIR / f"backtest_baselines_{args.uf}.csv"
    tabela.to_csv(saida, index=False)
    print(tabela.to_string(index=False, float_format=lambda x: f"{x:,.3f}"))
    print(f"Salvo: {saida}")


if __name__ == "__main__":
    main()