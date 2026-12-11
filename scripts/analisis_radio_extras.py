"""Experimentos A, B y C del apéndice 018 (continúan al 017).

    python scripts/analisis_radio_extras.py                       # semillas 0 1 2
    python scripts/analisis_radio_extras.py --semillas 0 --pares 500   # prueba corta

* **A. Error de los estimadores contra la teoría.** Sobre pares de pacientes al azar se compara cada estimador
  de distancia con la distancia exacta del espacio crudo (sesgo y desviación relativas) y con el error que
  predice la teoría: SimHash (Charikar 2002: P[bits distintos] = θ/π, error binomial), RP gaussiana (JL),
  Cauchy con mediana (Indyk 2006: error relativo ≈ π/(2√m)) y Cauchy con media geométrica (Li, Hastie y Church
  2007: d̂ = Π|y_j|^(1/m) · cos^m(π/(2m)), insesgada).
* **B. Media geométrica contra mediana.** Se reproducen EXACTAMENTE las consultas de Manhattan del apéndice 017
  (mismas semillas de regiones, N = 50) y se mide el radio con cada estimador de Cauchy.
* **C. Muestreo estratificado.** Radio crudo vs proyecciones con cuota de consultas por tipo de cáncer
  (min(30, 30 % del tipo)), N = 50, para tener cifras por tipo con suficientes consultas.

Salida: ``results/analisis/radio_extras/{A,B,C}_*.json`` (reanudable).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analisis_radio_proyecciones as base_mod  # noqa: E402
from analisis_radio_proyecciones import (  # noqa: E402
    ROOT, d_angulo, d_cauchy, d_euclid, evaluar, l1_a_todos, l1_matriz, log, normaliza,
)
from tcgaknn import analisis as an  # noqa: E402
from tcgaknn import radio  # noqa: E402
from tcgaknn.algoritmos.lp.e2lsh import E2LSH  # noqa: E402

OUT = ROOT / "results" / "analisis" / "radio_extras"
METRICAS = ("coseno", "euclidiana", "manhattan")


def d_cauchy_gm(Yc: np.ndarray, m: int, q: np.ndarray, base: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    """L1 estimada con la media geométrica insesgada de Li, Hastie y Church (2007), α = 1:
    d̂ = Π |Δy_j|^(1/m) · cos^m(π / (2m)). Se calcula en logaritmos."""
    Yb = Yc[base, :m]
    corr = m * np.log(np.cos(np.pi / (2 * m)))
    out = np.empty((q.size, base.size), dtype=np.float32)

    def f(a: int) -> None:
        for i in range(a, min(a + 16, q.size)):
            out[i] = np.exp(np.log(np.abs(Yb - Yc[q[i], :m]) + 1e-30).mean(axis=1) + corr)

    list(pool.map(f, range(0, q.size, 16)))
    return out


# ------------------------------------------------------------------ A: estimadores contra la teoría
def experimento_a(s, Z, Zd, U, L1, Yg, Ye, Yc, ms, n_pares, pool):
    n = Z.shape[0]
    rng = np.random.default_rng([s, 99])
    i = rng.integers(0, n, n_pares)
    j = rng.integers(0, n, n_pares)
    ok = i != j
    i, j = i[ok], j[ok]
    filas = []
    theta = np.arccos(np.clip((U[i] * U[j]).sum(1), -1, 1))
    eucl = np.sqrt(((Z[i].astype(np.float64) - Z[j]) ** 2).sum(1))
    l1 = np.array([float(L1[a, b]) for a, b in zip(i, j)]) if L1 is not None else np.abs(Zd[i] - Zd[j]).sum(1)
    Sg = Yg >= 0

    def reg(metrica, sk, m, est, true, teo_rel):
        rel = (est - true) / true
        filas.append({"semilla": s, "metrica": metrica, "sketch": sk, "m": m, "pares": int(true.size),
                      "sesgo_rel": float(rel.mean()), "desv_rel": float(rel.std()),
                      # error total (incluye el sesgo común de la matriz aleatoria de la semilla)
                      "rmse_rel": float(np.sqrt(np.mean(rel ** 2))),
                      "desv_rel_teoria": float(np.sqrt(np.mean(teo_rel ** 2)))})

    p = theta / np.pi
    for m in ms:
        ham = (Sg[i, :m] != Sg[j, :m]).sum(1)
        reg("coseno", "simhash", m, np.pi * ham / m, theta, np.pi * np.sqrt(p * (1 - p) / m) / theta)
        V = normaliza(Yg[:, :m])
        est = np.arccos(np.clip((V[i] * V[j]).sum(1), -1, 1))
        reg("coseno", "rp", m, est, theta, np.sin(theta) / (np.sqrt(m) * theta))   # var(cos^) ≈ (1−c²)²/m
        Vm = Ye[:, :m] / np.sqrt(m)
        est = np.sqrt(((Vm[i].astype(np.float64) - Vm[j]) ** 2).sum(1))
        reg("euclidiana", "rp", m, est, eucl, np.full(eucl.size, 1 / np.sqrt(2 * m)))   # var(d²/D²) = 2/m
        dif = np.abs(Yc[i, :m].astype(np.float64) - Yc[j, :m])
        reg("manhattan", "cauchy_mediana", m, np.median(dif, axis=1), l1, np.full(l1.size, np.pi / (2 * np.sqrt(m))))
        gm = np.exp(np.log(dif + 1e-30).mean(axis=1) + m * np.log(np.cos(np.pi / (2 * m))))
        reg("manhattan", "cauchy_gm", m, gm, l1, np.full(l1.size, np.pi / (2 * np.sqrt(m))))
    return filas


# ------------------------------------------------------------------ B y C
def espacios_de(metrica, U, Z, zn, L1, Yg, Ye, Yc, ms, q, base, pool, incluir_gm=False):
    proy = []
    if metrica == "coseno":
        D_raw = d_angulo(U, q, base)
        for m in ms:
            S = np.where(Yg[:, :m] >= 0, 1.0, -1.0).astype(np.float32)
            ham = (m - S[q] @ S[base].T) / 2.0
            proy.append(("simhash", m, (np.pi * ham / m).astype(np.float32)))
        for m in ms:
            proy.append(("rp", m, d_angulo(normaliza(Yg[:, :m]), q, base)))
    elif metrica == "euclidiana":
        D_raw = d_euclid(Z, zn.astype(np.float32), q, base)
        for m in ms:
            V = Ye[:, :m] / np.sqrt(m)
            proy.append(("rp", m, d_euclid(V, (V.astype(np.float64) ** 2).sum(1).astype(np.float32), q, base)))
    else:
        D_raw = np.asarray(L1[q][:, base], dtype=np.float32)
        for m in ms:
            proy.append(("cauchy_mediana", m, d_cauchy(Yc, m, q, base, pool)))
            if incluir_gm:
                proy.append(("cauchy_gm", m, d_cauchy_gm(Yc, m, q, base, pool)))
    return D_raw, proy


def funciones_centro(metrica, U, Z, Zd, zn, pool):
    if metrica == "coseno":
        return (lambda a, b, t: normaliza((U[a] + t * (U[b] - U[a]))[None, :])[0],
                lambda c: np.arccos(np.clip(U @ c, -1, 1)))
    if metrica == "euclidiana":
        return ((lambda a, b, t: (Z[a] + t * (Z[b] - Z[a])).astype(np.float32)),
                (lambda c: np.sqrt(np.maximum(zn + float((c.astype(np.float64) ** 2).sum()) - 2.0 * (Z @ c), 0.0))))
    return ((lambda a, b, t: Zd[a] + t * (Zd[b] - Zd[a])), (lambda c: l1_a_todos(c, Zd, pool)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--m", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--pares", type=int, default=4000)
    ap.add_argument("--n-regiones", type=int, default=1000)
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--solo", nargs="+", choices=["A", "B", "C"], default=["A", "B", "C"])
    ap.add_argument("--rehacer", action="store_true")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    mmax = max(args.m)

    cache = an.load_cache(ROOT / "data" / "analisis")
    y = np.asarray(cache["y"])
    n = y.size
    allp = np.arange(n)
    log("preparando Z")
    Z, info = an.fit_transform(cache["X"], allp, transform="log2")
    Z = Z.astype(np.float32)
    Zd = Z.astype(np.float64)
    U = an.unit_rows(Z)
    d = Z.shape[1]
    zn = (Zd ** 2).sum(1)
    pool = ThreadPoolExecutor(args.hilos)
    L1 = l1_matriz(Zd, ROOT / "data" / "analisis" / "dist_l1.npy", pool)
    rel = radio.REL_DEFECTO
    tipos, cuenta = np.unique(y, return_counts=True)
    cuotas = {str(t): int(min(30, np.floor(0.3 * c))) for t, c in zip(tipos, cuenta)}
    log(f"cuotas C: {sum(cuotas.values())} consultas; mínimas {sorted(cuotas.items(), key=lambda kv: kv[1])[:4]}")

    for s in args.semillas:
        tareas = {"A": OUT / f"A_s{s}.json", "B": OUT / f"B_manhattan_s{s}.json"}
        pend_C = [mt for mt in METRICAS if args.rehacer or not (OUT / f"C_{mt}_s{s}.json").exists()]
        pend = [k for k in args.solo if args.rehacer or (k == "C" and pend_C) or (k != "C" and not tareas[k].exists())]
        if not pend:
            log(f"semilla {s}: todo hecho")
            continue
        log(f"semilla {s}: proyecciones")
        Om = np.random.default_rng(10_000 + s).standard_normal((d, mmax)).astype(np.float32)
        Yg, Ye = U @ Om, Z @ Om
        Yc = E2LSH(p=1, r=mmax, L=1, seed=s, rerank="none").projections(Z).astype(np.float32)

        if "A" in pend:
            t0 = time.time()
            filas = experimento_a(s, Z, Zd, U, L1, Yg, Ye, Yc, args.m, args.pares, pool)
            tareas["A"].write_text(json.dumps(filas), encoding="utf-8")
            log(f"semilla {s} A: {len(filas)} filas ({time.time() - t0:.0f} s)")

        if "B" in pend:
            t0 = time.time()
            centro, dist = funciones_centro("manhattan", U, Z, Zd, zn, pool)
            # mismas regiones que el apéndice 017: rng [s, 2, 7] y N = [20, 50, 200]
            reg = radio.muestrear_regiones(n, centro, dist, [20, 50, 200], args.n_regiones,
                                           np.random.default_rng([s, 2, 7]))
            q = reg[50]["consultas"]
            base = np.setdiff1d(allp, q)
            D_raw, proy = espacios_de("manhattan", U, Z, zn, L1, Yg, Ye, Yc, args.m, q, base, pool, incluir_gm=True)
            rj = evaluar("manhattan", 50, s, q, reg[50]["radios"], y, D_raw, proy, rel, base)
            rj["exp"] = "B"
            tareas["B"].write_text(json.dumps(rj), encoding="utf-8")
            prev = OUT.parent / "radio_proyecciones" / f"manhattan_N50_s{s}.json"
            if prev.exists():
                p0 = {(e["espacio"], e["m"]): e["f1"] for e in json.loads(prev.read_text(encoding="utf-8"))["espacios"]}
                dif = max(abs(e["f1"] - p0[("cauchy", e["m"])]) for e in rj["espacios"] if e["espacio"] == "cauchy_mediana")
                log(f"semilla {s} B: reproducción del 017, máx dF1 de la mediana = {dif:.2e}")
            e = {(x["espacio"], x["m"]): x for x in rj["espacios"]}
            log(f"semilla {s} B: " + " | ".join(f"{k[0]}{k[1] or ''} F1 {v['f1']:.3f}" for k, v in e.items())
                + f" ({time.time() - t0:.0f} s)")

        if "C" in pend:
            for mi, mt in enumerate(METRICAS):
                if mt not in pend_C:
                    continue
                t0 = time.time()
                centro, dist = funciones_centro(mt, U, Z, Zd, zn, pool)
                reg = radio.muestrear_regiones_estratificado(n, y, centro, dist, 50, cuotas,
                                                             np.random.default_rng([s, mi, 11]))
                q = reg["consultas"]
                base = np.setdiff1d(allp, q)
                D_raw, proy = espacios_de(mt, U, Z, zn, L1, Yg, Ye, Yc, args.m, q, base, pool,
                                          incluir_gm=(mt == "manhattan"))
                rj = evaluar(mt, 50, s, q, reg["radios"], y, D_raw, proy, rel, base)
                rj["exp"] = "C"
                rj["centros_usados"] = reg["centros_usados"]
                (OUT / f"C_{mt}_s{s}.json").write_text(json.dumps(rj), encoding="utf-8")
                e = {(x["espacio"], x["m"]): x for x in rj["espacios"]}
                log(f"semilla {s} C {mt}: {q.size} consultas, {reg['centros_usados']} centros | "
                    + " | ".join(f"{k[0]}{k[1] or ''} F1 {v['f1']:.3f}" for k, v in e.items())
                    + f" ({time.time() - t0:.0f} s)")
        del Yg, Ye, Yc


if __name__ == "__main__":
    main()
