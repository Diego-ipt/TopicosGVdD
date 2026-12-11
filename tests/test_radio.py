"""Tests de regiones semialeatorias y curvas de radio con datos sintéticos de resultado conocido."""

import numpy as np
import pytest

from tcgaknn import radio


def _puntos(n=400, d=5, seed=0):
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, d))


def test_regiones_tienen_n_nodos_y_consultas_distintas():
    X = _puntos()
    dist = lambda c: np.linalg.norm(X - c, axis=1)
    centro = lambda a, b, t: X[a] + t * (X[b] - X[a])
    out = radio.muestrear_regiones(len(X), centro, dist, [20, 50], 100, np.random.default_rng(1))
    for k in (20, 50):
        q = out[k]["consultas"]
        assert q.size == 100 and np.unique(q).size == 100
        assert out[k]["radios"].size == 100
    # el radio de una región con más nodos es mayor o igual en promedio
    assert out[50]["radios"].mean() > out[20]["radios"].mean()


def test_consulta_pertenece_a_la_region():
    """Con N = 1 la región es un solo nodo: la consulta debe ser el nodo más cercano al centro."""
    X = _puntos(n=200)
    visto = []

    def dist(c):
        visto.append(int(np.argmin(np.linalg.norm(X - c, axis=1))))
        return np.linalg.norm(X - c, axis=1)

    centro = lambda a, b, t: X[a] + t * (X[b] - X[a])
    out = radio.muestrear_regiones(len(X), centro, dist, [1], 30, np.random.default_rng(2))
    assert set(out[1]["consultas"].tolist()) <= set(visto)


def test_estratificado_cumple_cuotas():
    rng0 = np.random.default_rng(5)
    X = rng0.standard_normal((600, 4))
    y = np.array(["A"] * 400 + ["B"] * 150 + ["C"] * 50)
    X[400:550] += 3.0          # B y C en zonas distintas de A
    X[550:] -= 3.0
    dist = lambda c: np.linalg.norm(X - c, axis=1)
    centro = lambda a, b, t: X[a] + t * (X[b] - X[a])
    cuotas = {"A": 20, "B": 15, "C": 5}
    out = radio.muestrear_regiones_estratificado(600, y, centro, dist, 30, cuotas, np.random.default_rng(1))
    q = out["consultas"]
    assert np.unique(q).size == 40
    assert {t: int((y[q] == t).sum()) for t in "ABC"} == cuotas
    assert out["centros_usados"] >= 40


def test_estratificado_cuota_imposible():
    X = _puntos(n=100)
    y = np.array(["A"] * 99 + ["B"])
    dist = lambda c: np.linalg.norm(X - c, axis=1)
    centro = lambda a, b, t: X[a] + t * (X[b] - X[a])
    with pytest.raises(RuntimeError):
        radio.muestrear_regiones_estratificado(100, y, centro, dist, 5, {"A": 2, "B": 2}, np.random.default_rng(0), max_centros=300)


def test_n_invalido():
    X = _puntos(n=50)
    with pytest.raises(ValueError):
        radio.muestrear_regiones(50, lambda a, b, t: X[a], lambda c: np.zeros(50), [60], 5, np.random.default_rng(0))


def test_curvas_coinciden_con_calculo_a_mano():
    # 2 consultas de tipos A y B; base de 4 pacientes (A, A, B, B).
    y_b = np.array(["A", "A", "B", "B"])
    y_q = np.array(["A", "B"])
    D = np.array([[1.0, 2.0, 3.0, 4.0],      # consulta A: vecinos A a 1 y 2; B a 3 y 4
                  [4.0, 3.0, 2.0, 1.0]])     # consulta B
    c = radio.curvas_radio(D, y_q, y_b, rel=np.array([1.0]), med=2.0)
    # rel 1,0 → R=2: cada consulta halla 2 del mismo tipo y 0 del otro
    assert c["prec"][0] == pytest.approx(1.0)
    assert c["cob"][0] == pytest.approx(1.0)
    assert c["f1"][0] == pytest.approx(1.0)
    # rel 0,5 → R=1: cada consulta halla 1 del mismo tipo de 2 → cobertura 0,5; precisión 1
    c2 = radio.curvas_radio(D, y_q, y_b, rel=np.array([0.5, 1.5]), med=2.0)
    assert c2["prec"][0] == pytest.approx(1.0)
    assert c2["cob"][0] == pytest.approx(0.5)
    # radio 1,5 → R=3: halla los 2 del mismo tipo y 1 de otro → precisión 4/6
    assert c2["prec"][1] == pytest.approx(4 / 6)
    assert c2["cob"][1] == pytest.approx(1.0)
    assert c2["f1"][1] == pytest.approx(2 * (4 / 6) * 1.0 / (4 / 6 + 1.0))
    assert c2["sin_vecinos"].tolist() == [0.0, 0.0]


def test_sin_vecinos_y_por_tipo():
    y_b = np.array(["A", "A", "B"])
    y_q = np.array(["A", "B"])
    D = np.array([[5.0, 5.0, 5.0], [5.0, 5.0, 0.5]])
    c = radio.curvas_radio(D, y_q, y_b, rel=np.array([1.0]), med=1.0)  # R = 1
    assert c["sin_vecinos"][0] == pytest.approx(0.5)               # la consulta A no halla a nadie
    assert c["tipos"].tolist() == ["A", "B"]
    assert c["n_consultas_tipo"].tolist() == [1, 1]
    assert c["cob_tipo"][:, 0].tolist() == pytest.approx([0.0, 1.0])
    assert c["prec_tipo"][1, 0] == pytest.approx(1.0)


def test_identidad_no_pierde_nada():
    """Una 'proyección' idéntica a los datos da la misma curva y Jaccard 1."""
    rng = np.random.default_rng(3)
    D = rng.random((30, 80))
    y_b = rng.choice(["A", "B", "C"], 80)
    y_q = rng.choice(["A", "B", "C"], 30)
    c1 = radio.curvas_radio(D, y_q, y_b)
    c2 = radio.curvas_radio(D.copy(), y_q, y_b)
    assert np.allclose(c1["f1"], c2["f1"])
    assert radio.jaccard_vecindarios(D, D, 0.4, 0.4) == 1.0


def test_loo_cobertura_y_mediana():
    y = np.array(["A", "A", "B", "B"])
    D = np.array([[np.inf, 1.0, 3.0, 4.0],
                  [1.0, np.inf, 3.0, 4.0],
                  [3.0, 3.0, np.inf, 1.0],
                  [4.0, 4.0, 1.0, np.inf]])
    assert radio.mediana_fuera_diagonal(D) == pytest.approx(np.median([1, 3, 4, 1, 3, 4, 3, 3, 1, 4, 4, 1]))
    c = radio.curvas_radio(D, y, y, rel=np.array([1.0]), med=2.0, loo=True)   # R = 2
    # cada consulta halla a su único compañero de tipo (cobertura 1 con el divisor n_tipo − 1) y a ningún otro
    assert c["cob"][0] == pytest.approx(1.0)
    assert c["prec"][0] == pytest.approx(1.0)
    # sin loo la cobertura se subestima (divide por 2 y no por 1)
    c2 = radio.curvas_radio(D, y, y, rel=np.array([1.0]), med=2.0, loo=False)
    assert c2["cob"][0] == pytest.approx(0.5)


def test_confusion_y_k_ocurrencias():
    y = np.array(["A", "A", "B", "B"])
    D = np.array([[np.inf, 1.0, 3.0, 4.0],
                  [1.0, np.inf, 3.0, 4.0],
                  [3.0, 3.0, np.inf, 1.0],
                  [4.0, 4.0, 1.0, np.inf]])
    conf, tipos = radio.confusion_vecinos(D, y, 3.5)
    assert tipos.tolist() == ["A", "B"]
    assert conf.tolist() == [[2.0, 2.0], [2.0, 2.0]]    # radio 3,5: A halla 1 A y 1 B por consulta; B igual
    cnt = radio.k_ocurrencias(D, k=1)
    assert cnt.tolist() == [1, 1, 1, 1] and cnt.sum() == 4


def test_jaccard_parcial():
    A = np.array([[0.1, 0.9, 0.1]])
    B = np.array([[0.1, 0.1, 0.9]])
    assert radio.jaccard_vecindarios(A, B, 0.5, 0.5) == pytest.approx(1 / 3)
