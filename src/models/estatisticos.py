import numpy as np
from statsmodels.tsa.holtwinters import ExponentialSmoothing

from src.models.baselines import _preparar

PERIODO = 12


def previsao_holt_winters(
    treino,
    horizonte: int,
    periodo: int = PERIODO,
    amortecida: bool = False,
    sazonalidade: str = "add",
) -> np.ndarray:

    if sazonalidade not in ("add", "mul"):
        raise ValueError("sazonalidade precisa ser 'add' ou 'mul'")
    treino = _preparar(treino, horizonte, minimo=2 * periodo)
    modelo = ExponentialSmoothing(
        treino,
        trend="add",
        damped_trend=amortecida,
        seasonal=sazonalidade,
        seasonal_periods=periodo,
        initialization_method="estimated",
    ).fit()
    return np.asarray(modelo.forecast(horizonte), dtype=float)


def _holt_winters(amortecida: bool, sazonalidade: str):

    def previsor(treino, horizonte):
        return previsao_holt_winters(
            treino, horizonte, amortecida=amortecida, sazonalidade=sazonalidade
        )

    return previsor


MODELOS = {
    "hw_aditivo": _holt_winters(amortecida=False, sazonalidade="add"),
    "hw_amortecido": _holt_winters(amortecida=True, sazonalidade="add"),
    "hw_multiplicativo": _holt_winters(amortecida=True, sazonalidade="mul"),
}

PARAMS = {
    "hw_aditivo": {"familia": "holt_winters", "amortecida": False, "sazonalidade": "add"},
    "hw_amortecido": {"familia": "holt_winters", "amortecida": True, "sazonalidade": "add"},
    "hw_multiplicativo": {"familia": "holt_winters", "amortecida": True, "sazonalidade": "mul"},
}