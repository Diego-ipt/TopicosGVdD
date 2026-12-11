"""Radio de búsqueda con TODOS los pacientes como consulta (leave-one-out) + análisis de causas (apéndice 018).

    python scripts/analisis_radio_completo.py                         # semillas 0 y 1 (proyecciones)
    python scripts/analisis_radio_completo.py --submuestra 1500 --semillas 0 --m 64   # prueba corta

Sin muestreo de consultas: cada uno de los 9.227 pacientes es consulta contra los otros 9.226. Para cada
distancia (coseno, euclidiana, Manhattan) se mide la curva de radio sobre el espacio crudo (20.311 genes) y
sobre sus proyecciones (SimHash y RP gaussiana para coseno; RP gaussiana para euclidiana; Cauchy con mediana y
con media geométrica para Manhattan; m = 64, 256, 1.024), con precisión, cobertura y F1 globales y por tipo
de cáncer, y el Jaccard de vecindarios crudo vs proyección.

Análisis de causas (solo sobre el crudo, no depende de la semilla; ``LOO_causas_<distancia>.json``):

* matriz de confusión de vecindarios en el radio óptimo (de qué tipo son los vecinos de cada tipo);
* hubness: distribución de N_10 (cuántas veces es vecino cada paciente) y su asimetría;
* distancia mediana de cada tipo a su propio tipo y a los demás (contraste intra / inter).

Salida en ``results/analisis/radio_completo/``.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.stats import skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analisis_radio_extras import d_cauchy_gm  # noqa: E402
from analisis_radio_proyecciones import ROOT, evaluar, l1_matriz, log, normaliza  # noqa: E402
from tcgaknn import analisis as an  # noqa: E402
from tcgaknn import radio  # noqa: E402
from tcgaknn.algoritmos.lp.e2lsh import E2LSH  # noqa: E402

OUT = ROOT / "results" / "analisis" / "radio_completo"
METRICAS = ("coseno", "euclidiana", "manhattan")


def con_diagonal_inf(D: np.ndarray) -> np.ndarray:
    np.fill_diagonal(D, np.inf)
    return D


def gram_bloques(A: np.ndarray, f, bloque: int = 1000) -> np.ndarray:
    """n × n float32 donde cada bloque de filas es f(A[a:b] @ A.T)."""
    n = A.shape[0]
    D = np.empty((n, n), dtype=np.float32)
    for a in range(0, n, bloque):
        D[a:a + bloque] = f(A[a:a + bloque] @ A.T, a, min(a + bloque, n))
    return con_diagonal_inf(D)


def d_angulo_completo(V: np.ndarray) -> np.ndarray:
    return gram_bloques(V.astype(np.float32), lambda G, a, b: np.arccos(np.clip(G, -1.0, 1.0)))


def d_euclid_completo(V: np.ndarray) -> np.ndarray:
    nv = (V.astype(np.float64) ** 2).sum(1).astype(np.float32)
    V = V.astype(np.float32)
    return gram_bloques(V, lambda G, a, b: np.sqrt(np.maximum(nv[a:b, None] + nv[None, :] - 2.0 * G, 0.0)))


def d_simhash_completo(Yg: np.ndarray, m: int) -> np.ndarray:
    S = np.where(Yg[:, :m] >= 0, 1.0, -1.0).astype(np.float32)
    return gram_bloques(S, lambda G, a, b: np.pi * ((m - G) / 2.0) / m)


def d_cauchy_completo(Yc: np.ndarray, m: int, pool: ThreadPoolExecutor, gm: bool) -> np.ndarray:
    n = Yc.shape[0]
    todos = np.arange(n)
    if gm:
        D = d_cauchy_gm(Yc, m, todos, todos, pool)
    else:
        Ym = Yc[:, :m]
        D = np.empty((n, n), dtype=np.float32)

        def f(a: int) -> None:
            for i in range(a, min(a + 16, n)):
                D[i] = np.median(np.abs(Ym - Ym[i]), axis=1)

        list(pool.map(f, range(0, n, 16)))
    return con_diagonal_inf(D)


def analisis_causas(D: np.ndarray, y: np.ndarray, R: float, med: float) -> dict:
    """Confusión de vecindarios, hubness y contraste intra/inter tipo sobre el espacio crudo."""
    conf, tipos = radio.confusion_vecinos(D, y, R)
    n_k = radio.k_ocurrencias(D, k=10)
    hubs = np.argsort(n_k)[::-1][:30]
    intra, inter = np.zeros(y.size), np.zeros(y.size)
    for i in range(y.size):
        mismo = y == y[i]
        mismo[i] = False
        intra[i] = np.median(D[i, mismo])
        inter[i] = np.median(D[i, ~(y == y[i])])
    tabla = []
    for j, t in enumerate(tipos):
        s = y == t
        tabla.append({"tipo": str(t), "n": int(s.sum()), "intra_rel": float(np.median(intra[s]) / med),
                      "inter_rel": float(np.median(inter[s]) / med),
                      "contraste": float(np.median(inter[s]) / np.median(intra[s])),
                      "nk_medio": float(n_k[s].mean()), "nk_max": int(n_k[s].max()),
                      "vecinos_en_radio_propio": float(conf[j, j]), "vecinos_en_radio_total": float(conf[j].sum())})
    return {"tipos": [str(t) for t in tipos], "confusion": conf.tolist(), "radio_abs": float(R),
            "hubness": {"k": 10, "asimetria": float(skew(n_k)), "max": int(n_k.max()),
                        "frac_nunca_vecino": float((n_k == 0).mean()),
                        "top30_tipos": {str(t): int((y[hubs] == t).sum()) for t in np.unique(y[hubs])}},
            "por_tipo": tabla}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--m", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--submuestra", type=int, default=0, help="usa solo n pacientes al azar (prueba rápida)")
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--rehacer", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mmax = max(args.m)

    cache = an.load_cache(ROOT / "data" / "analisis")
    y = np.asarray(cache["y"])
    log("preparando Z")
    Z, _ = an.fit_transform(cache["X"], np.arange(y.size), transform="log2")
    Z = Z.astype(np.float32)
    pool = ThreadPoolExecutor(args.hilos)
    Zd = Z.astype(np.float64)
    L1 = np.asarray(l1_matriz(Zd, ROOT / "data" / "analisis" / "dist_l1.npy", pool))
    if args.submuestra:
        idx = np.sort(np.random.default_rng(0).choice(y.size, args.submuestra, replace=False))
        Z, y, L1 = Z[idx], y[idx], L1[np.ix_(idx, idx)]
        log(f"SUBMUESTRA de {idx.size} pacientes (solo prueba)")
    del Zd
    U = an.unit_rows(Z)
    n, d = Z.shape
    rel = radio.REL_DEFECTO
    allp = np.arange(n)
    etq = "_sub" if args.submuestra else ""
    log(f"cohorte: {n} pacientes, {d} genes, {np.unique(y).size} tipos")

    for s in args.semillas:
        pend = [mt for mt in METRICAS if args.rehacer or not (OUT / f"LOO_{mt}_s{s}{etq}.json").exists()]
        if not pend:
            log(f"semilla {s}: todo hecho")
            continue
        log(f"semilla {s}: proyecciones")
        Om = np.random.default_rng(10_000 + s).standard_normal((d, mmax)).astype(np.float32)
        Yg, Ye = U @ Om, Z @ Om
        Yc = E2LSH(p=1, r=mmax, L=1, seed=s, rerank="none").projections(Z).astype(np.float32)
        for mt in pend:
            t0 = time.time()
            if mt == "coseno":
                D_raw = d_angulo_completo(U)
                proy = [("simhash", m, (lambda m=m: d_simhash_completo(Yg, m))) for m in args.m]
                proy += [("rp", m, (lambda m=m: d_angulo_completo(normaliza(Yg[:, :m])))) for m in args.m]
            elif mt == "euclidiana":
                D_raw = d_euclid_completo(Z)
                proy = [("rp", m, (lambda m=m: d_euclid_completo(Ye[:, :m] / np.sqrt(m)))) for m in args.m]
            else:
                D_raw = con_diagonal_inf(L1.astype(np.float32).copy())
                proy = []
                for m in args.m:
                    proy.append(("cauchy_mediana", m, (lambda m=m: d_cauchy_completo(Yc, m, pool, False))))
                    proy.append(("cauchy_gm", m, (lambda m=m: d_cauchy_completo(Yc, m, pool, True))))
            rj = evaluar(mt, 0, s, allp, np.zeros(1), y, D_raw, proy, rel, allp, loo=True)
            rj["exp"] = "LOO"
            (OUT / f"LOO_{mt}_s{s}{etq}.json").write_text(json.dumps(rj), encoding="utf-8")
            e = {(x["espacio"], x["m"]): x for x in rj["espacios"]}
            log(f"semilla {s} {mt}: " + " | ".join(f"{k[0]}{k[1] or ''} F1 {v['f1']:.3f} J {v['jaccard']:.2f}"
                                                  for k, v in e.items()) + f" ({time.time() - t0:.0f} s)")
            fc = OUT / f"LOO_causas_{mt}{etq}.json"
            if not fc.exists() or args.rehacer:
                t1 = time.time()
                crudo = e[("crudo", None)]
                R = crudo["rel_mejor"] * crudo["mediana"]
                fc.write_text(json.dumps(analisis_causas(D_raw, y, R, crudo["mediana"])), encoding="utf-8")
                log(f"análisis de causas {mt}: listo ({time.time() - t1:.0f} s)")
            del D_raw
        del Yg, Ye, Yc


if __name__ == "__main__":
    main()
