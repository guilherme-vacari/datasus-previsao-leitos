import pandas as pd
import pandera.pandas as pa


def _sem_buracos(df: pd.DataFrame) -> bool:
    """True se a série tem todos os meses entre o primeiro e o último."""
    if df.empty:
        return False
    esperado = pd.date_range(df["mes"].min(), df["mes"].max(), freq="MS")
    return set(df["mes"]) == set(esperado)


SCHEMA_SERIE = pa.DataFrameSchema(
    columns={
        "mes": pa.Column(
            pa.DateTime,
            checks=pa.Check(lambda s: s.dt.day == 1, error="mes deve ser o dia 1"),
            unique=True,
        ),
        "internacoes": pa.Column(int, checks=pa.Check.gt(0)),
        "dias_leito": pa.Column(float, coerce=True,checks=pa.Check.gt(0)),
    },
    checks=pa.Check(_sem_buracos, error="há meses faltando na série"),
    strict=True,
    coerce=False,
)


def validar_serie(df: pd.DataFrame) -> pd.DataFrame:
    """Valida a série mensal; levanta pandera.errors.SchemaError se algo estiver errado."""
    return SCHEMA_SERIE.validate(df, lazy=True)