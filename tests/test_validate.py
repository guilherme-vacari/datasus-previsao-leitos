import pandas as pd
import pandera.pandas as pa
import pytest

from src.features.validate import validar_serie


def _serie_valida(n=6):
    return pd.DataFrame(
        {
            "mes": pd.date_range("2023-01-01", periods=n, freq="MS"),
            "internacoes": [1000 + i for i in range(n)],
            "dias_leito": [4000.0 + i for i in range(n)],
        }
    )


def test_serie_valida_passa():
    df = _serie_valida()
    resultado = validar_serie(df)
    assert len(resultado) == len(df)


def test_mes_faltando_levanta_erro():
    df = _serie_valida().drop(index=2)
    with pytest.raises(pa.errors.SchemaErrors):
        validar_serie(df)


def test_mes_duplicado_levanta_erro():
    df = pd.concat([_serie_valida(), _serie_valida().iloc[[0]]], ignore_index=True)
    with pytest.raises(pa.errors.SchemaErrors):
        validar_serie(df)


def test_internacoes_zero_levanta_erro():
    df = _serie_valida()
    df.loc[0, "internacoes"] = 0
    with pytest.raises(pa.errors.SchemaErrors):
        validar_serie(df)


def test_coluna_inesperada_levanta_erro():
    df = _serie_valida().assign(extra=1)
    with pytest.raises((pa.errors.SchemaError, pa.errors.SchemaErrors)):
        validar_serie(df)