import pytest

from src.models import metrics


def test_previsao_perfeita_tem_erro_zero():
    assert metrics.mae([100, 200], [100, 200]) == 0
    assert metrics.wape([100, 200], [100, 200]) == 0


def test_exemplo_conhecido():
    real = [100, 200]
    previsto = [110, 180]
    assert metrics.mae(real, previsto) == pytest.approx(15)
    assert metrics.wape(real, previsto) == pytest.approx(0.1)


def test_tamanhos_diferentes_levantam_erro():
    with pytest.raises(ValueError):
        metrics.mae([1, 2], [1])
    with pytest.raises(ValueError):
        metrics.wape([1,2], [1])


def test_wape_com_soma_real_zero_levantam_erro():
    with pytest.raises(ValueError):
        metrics.wape([0,0], [1,1])


def test_entrada_vazia_levanta_erro():
    with pytest.raises(ValueError):
        metrics.wape([], [])