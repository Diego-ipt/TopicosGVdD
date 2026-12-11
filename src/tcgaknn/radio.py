"""Radio de búsqueda: regiones semialeatorias, curvas de precisión/cobertura/F1 y acuerdo de vecindarios.

Se usa en ``scripts/analisis_radio_proyecciones.py`` para comparar el radio medido sobre los datos
crudos con el medido sobre sus proyecciones (apéndice 017).

Definiciones (iguales a ``scripts/analisis_radio_medidas.py``, diapositiva 7 del avance):

* radio relativo REL = radio / distancia mediana de todos los pares consulta-base del espacio;
* precisión agregada = aciertos / (aciertos + ruido), sumados sobre las consultas;
* cobertura = promedio por consulta de (aciertos de la consulta / pacientes de su tipo en la base);
* F1 = media armónica de precisión y cobertura.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

REL_DEFECTO = np.linspace(0.30, 1.10, 41)


def muestrear_regiones(
    n: int,
    centro_fn: Callable[[int, int, float], np.ndarray],
    dist_fn: Callable[[np.ndarray], np.ndarray],
    n_nodos: Sequence[int],
    n_regiones: int,
    rng: np.random.Generator,
    max_intentos: int | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """Elige consultas bajo regiones semialeatorias, una por región, para varios tamaños N a la vez.

    Cada región se arma así:

    1. se sortean dos nodos distintos ``a``, ``b`` y ``t ~ U(0, 1)``; el centro es ``centro_fn(a, b, t)``
       (p. ej. el punto intermedio entre ambos);
    2. la región son los N nodos más cercanos al centro según ``dist_fn(centro)``, así que toda región
       contiene exactamente N nodos (radio adaptativo);
    3. la consulta es **un nodo cualquiera de la región**, elegido al azar y distinto de las consultas
       anteriores de ese N.

    Los centros son comunes a todos los N (se calcula una vez la distancia del centro a todos los nodos),
    pero cada N sortea su propia consulta.

    Devuelve ``{N: {"consultas": índices ordenados, "radios": distancia del centro al N-ésimo nodo
    de cada región (en el orden de sorteo)}}``.
    """
    n_nodos = sorted(set(int(k) for k in n_nodos))
    if n_nodos[0] < 1 or n_nodos[-1] > n - 1:
        raise ValueError("N debe estar entre 1 y n−1")
    if n_regiones > n - 1:
        raise ValueError("no hay tantos nodos para consultas distintas")
    kmax = n_nodos[-1]
    elegidas: dict[int, list[int]] = {k: [] for k in n_nodos}
    vistos: dict[int, set[int]] = {k: set() for k in n_nodos}
    radios: dict[int, list[float]] = {k: [] for k in n_nodos}
    intentos = 0
    limite = max_intentos if max_intentos is not None else 50 * n_regiones
    while any(len(v) < n_regiones for v in elegidas.values()):
        intentos += 1
        if intentos > limite:
            raise RuntimeError("no se lograron las regiones pedidas (demasiadas consultas repetidas)")
        a, b = rng.choice(n, 2, replace=False)
        t = float(rng.random())
        d = np.asarray(dist_fn(centro_fn(int(a), int(b), t)))
        if d.shape != (n,):
            raise ValueError("dist_fn debe devolver una distancia por nodo")
        cerca = np.argpartition(d, kmax - 1)[:kmax]
        cerca = cerca[np.argsort(d[cerca], kind="stable")]
        for k in n_nodos:
            if len(elegidas[k]) >= n_regiones:
                continue
            region = cerca[:k]
            libres = [int(i) for i in region if int(i) not in vistos[k]]
            if not libres:
                continue
            q = int(rng.choice(libres))
            vistos[k].add(q)
            elegidas[k].append(q)
            radios[k].append(float(d[region[-1]]))
    return {
        k: {"consultas": np.sort(np.asarray(elegidas[k], dtype=np.int64)),
            "radios": np.asarray(radios[k], dtype=np.float64)}
        for k in n_nodos
    }


def muestrear_regiones_estratificado(
    n: int,
    y: np.ndarray,
    centro_fn: Callable[[int, int, float], np.ndarray],
    dist_fn: Callable[[np.ndarray], np.ndarray],
    n_nodos: int,
    cuotas: dict,
    rng: np.random.Generator,
    max_centros: int = 100_000,
) -> dict:
    """Como ``muestrear_regiones`` pero con cuota de consultas por tipo de cáncer.

    Cada región tiene ``n_nodos`` nodos (los más cercanos a un centro semialeatorio). El centro parte de
    un paciente ``a`` del tipo con cuota abierta (tipo sorteado con probabilidad proporcional a la cuota que
    falta) y se desplaza una fracción ``t ~ U(0, 0.5)`` hacia otro paciente ``b`` cualquiera: así los tipos
    raros también quedan cubiertos por alguna región. La consulta es un nodo al azar de la región entre los
    que pertenecen a un tipo con cuota abierta y no fueron elegidos. Se repite hasta cumplir todas las
    cuotas (o agotar ``max_centros``, en cuyo caso se avisa con una excepción). Devuelve ``consultas``
    (ordenadas), ``radios`` y ``centros_usados``.
    """
    y = np.asarray(y)
    if y.shape != (n,):
        raise ValueError("y debe tener una etiqueta por nodo")
    falta = {t: int(c) for t, c in cuotas.items() if c > 0}
    por_tipo = {t: np.flatnonzero(y == t) for t in falta}
    if any(v.size == 0 for v in por_tipo.values()):
        raise ValueError("hay un tipo con cuota y sin nodos")
    vistos: set[int] = set()
    elegidas: list[int] = []
    radios: list[float] = []
    centros = 0
    while falta:
        centros += 1
        if centros > max_centros:
            raise RuntimeError(f"cuotas sin cumplir tras {max_centros} centros: {falta}")
        abiertos = list(falta)
        pesos = np.array([falta[k] for k in abiertos], dtype=np.float64)
        tipo = abiertos[int(rng.choice(len(abiertos), p=pesos / pesos.sum()))]
        a = int(rng.choice(por_tipo[tipo]))
        b = int(rng.integers(n))
        while b == a:
            b = int(rng.integers(n))
        t = 0.5 * float(rng.random())
        d = np.asarray(dist_fn(centro_fn(a, b, t)))
        cerca = np.argpartition(d, n_nodos - 1)[:n_nodos]
        cerca = cerca[np.argsort(d[cerca], kind="stable")]
        libres = [int(i) for i in cerca if int(i) not in vistos and falta.get(y[i], 0) > 0]
        if not libres:
            continue
        q = int(rng.choice(libres))
        vistos.add(q)
        elegidas.append(q)
        radios.append(float(d[cerca[-1]]))
        falta[y[q]] -= 1
        if falta[y[q]] == 0:
            del falta[y[q]]
    return {"consultas": np.sort(np.asarray(elegidas, dtype=np.int64)),
            "radios": np.asarray(radios, dtype=np.float64), "centros_usados": centros}


def mediana_fuera_diagonal(D: np.ndarray) -> float:
    """Mediana de los pares i ≠ j de una matriz cuadrada cuya diagonal vale +inf (leave-one-out).

    Los +inf de la diagonal quedan al final del orden, así que la mediana de los n(n−1) valores finitos
    es el promedio de los elementos de rango n(n−1)/2 − 1 y n(n−1)/2 del arreglo completo.
    """
    n = D.shape[0]
    total = n * (n - 1)
    k = total // 2
    plano = np.partition(np.asarray(D, dtype=np.float32).ravel(), [k - 1, k])
    return float(0.5 * (plano[k - 1] + plano[k])) if total % 2 == 0 else float(plano[k])


def curvas_radio(
    D: np.ndarray,
    y_q: np.ndarray,
    y_b: np.ndarray,
    rel: np.ndarray = REL_DEFECTO,
    med: float | None = None,
    loo: bool = False,
) -> dict:
    """Precisión, cobertura, F1 y consultas sin vecinos según el radio relativo.

    ``D`` es consultas × base (distancias de un mismo espacio). ``med`` es la distancia mediana;
    si no se da, es la mediana de todo ``D``. Devuelve además las mismas curvas por tipo de cáncer
    de la consulta (``tipos``, ``n_consultas_tipo``, ``prec_tipo``, ``cob_tipo``, ``f1_tipo``).

    Con ``loo=True`` (leave-one-out) ``D`` es n × n con la diagonal en +inf, las consultas son todos los
    nodos (``y_q`` = ``y_b``) y la base de cada consulta excluye a la propia: la cobertura divide por
    (pacientes de su tipo − 1) y la mediana se calcula sin la diagonal.
    """
    D = np.asarray(D)
    rel = np.asarray(rel, dtype=np.float64)
    nq = D.shape[0]
    if loo and (D.shape[0] != D.shape[1] or len(y_q) != len(y_b)):
        raise ValueError("loo exige una matriz cuadrada con consultas = base")
    if med is None:
        med = mediana_fuera_diagonal(D) if loo else float(np.median(D))
    med = float(med)
    R = rel * med
    tipos = np.unique(y_q)
    pos_t = {t: i for i, t in enumerate(tipos)}
    tot_base = {t: int((y_b == t).sum()) for t in tipos}
    mis = np.zeros(R.size)
    otr = np.zeros(R.size)
    cob = np.zeros(R.size)
    sin = np.zeros(R.size)
    mis_t = np.zeros((tipos.size, R.size))
    otr_t = np.zeros((tipos.size, R.size))
    cob_t = np.zeros((tipos.size, R.size))
    nq_t = np.zeros(tipos.size)
    for i in range(nq):
        mismo = y_b == y_q[i]
        cm = np.searchsorted(np.sort(D[i, mismo]), R, side="right")
        co = np.searchsorted(np.sort(D[i, ~mismo]), R, side="right")
        mis += cm
        otr += co
        sin += (cm + co) == 0
        c = cm / (tot_base[y_q[i]] - 1 if loo else tot_base[y_q[i]])
        cob += c
        j = pos_t[y_q[i]]
        mis_t[j] += cm
        otr_t[j] += co
        cob_t[j] += c
        nq_t[j] += 1
    return {
        "rel": rel, "mediana": med,
        **_metricas(mis, otr, cob / nq),
        "sin_vecinos": sin / nq,
        "tipos": tipos, "n_consultas_tipo": nq_t,
        **{f"{k}_tipo": v for k, v in
           _metricas(mis_t, otr_t, cob_t / np.maximum(nq_t, 1)[:, None]).items()},
    }


def _metricas(mis: np.ndarray, otr: np.ndarray, cob: np.ndarray) -> dict[str, np.ndarray]:
    tot = mis + otr
    prec = np.where(tot > 0, mis / np.maximum(tot, 1), 0.0)   # sin vecinos → precisión 0 (no cuenta)
    den = prec + cob
    f1 = np.where(den > 0, 2 * prec * cob / np.maximum(den, 1e-12), 0.0)
    return {"prec": prec, "cob": cob, "f1": f1}


def confusion_vecinos(D: np.ndarray, y: np.ndarray, R: float, bloque: int = 500) -> tuple[np.ndarray, np.ndarray]:
    """Matriz de confusión de vecindarios dentro del radio absoluto ``R`` (D: n × n, diagonal +inf).

    ``conf[i, j]`` = número de vecinos de tipo j dentro del radio, sumados sobre todas las consultas de tipo i.
    Devuelve ``(conf, tipos)``. La diagonal de ``conf`` son los aciertos; el resto, el ruido y de qué tipo viene.
    """
    y = np.asarray(y)
    tipos = np.unique(y)
    idx = np.searchsorted(tipos, y)
    onehot = np.zeros((y.size, tipos.size), dtype=np.float32)
    onehot[np.arange(y.size), idx] = 1.0
    conf = np.zeros((tipos.size, tipos.size), dtype=np.float64)
    for a in range(0, D.shape[0], bloque):
        cnt = (np.asarray(D[a:a + bloque]) <= R).astype(np.float32) @ onehot
        np.add.at(conf, idx[a:a + bloque], cnt)
    return conf, tipos


def k_ocurrencias(D: np.ndarray, k: int = 10, bloque: int = 500) -> np.ndarray:
    """N_k(x): cuántas veces cada nodo aparece entre los k vecinos más cercanos de otro (D: n × n, diagonal +inf).

    Su asimetría es la 'hubness' (Radovanović et al., JMLR 2010).
    """
    n = D.shape[0]
    cuenta = np.zeros(n, dtype=np.int64)
    for a in range(0, n, bloque):
        vec = np.argpartition(np.asarray(D[a:a + bloque]), k - 1, axis=1)[:, :k]
        cuenta += np.bincount(vec.ravel(), minlength=n)
    return cuenta


def mejor_indice(f1: np.ndarray) -> int:
    """Índice del radio con F1 máximo (primer máximo)."""
    return int(np.argmax(f1))


def jaccard_vecindarios(D_a: np.ndarray, D_b: np.ndarray, R_a: float, R_b: float) -> float:
    """Jaccard agregado entre los vecindarios ``D_a ≤ R_a`` y ``D_b ≤ R_b`` (misma forma consultas × base)."""
    A = np.asarray(D_a) <= R_a
    B = np.asarray(D_b) <= R_b
    union = np.logical_or(A, B).sum()
    return float(np.logical_and(A, B).sum() / union) if union else 1.0
