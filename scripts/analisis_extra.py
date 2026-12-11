"""Medidas adicionales para la presentación (misma cohorte y caché que analisis_preliminar.py).

    python scripts/analisis_extra.py

Salidas:
- ``results/analisis/extra.json``: exactitud del k-NN exacto por distancia y escala (300 consultas),
  error angular del sketch y ángulos de los vecinos.
- ``results/analisis/extra_arrays.npz``: ángulos reales/estimados (para el diagrama de dispersión) y
  ángulo mediano por rango de vecino.
- ``results/mapa/tsne_a3.csv``: t-SNE de la cohorte con A3 (9.227 pacientes).
"""

from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcgaknn import analisis as an  # noqa: E402

N_Q = 300
K = 256


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    N = y.size
    allp = np.arange(N)
    q = an.query_sample(y, N_Q, seed=0)
    base = np.setdiff1d(allp, q)
    out: dict = {"consultas": int(q.size), "base": int(base.size)}

    log("log2 + z")
    Z, _ = an.fit_transform(X, allp, transform="log2")
    U = an.unit_rows(Z)

    # 1. Acierto del k-NN exacto por distancia y escala
    acc = {}
    log("coseno / L2 / L1 sobre log2 + z")
    Dcos = np.sqrt(an.sq_dists(U[q], U[base]))
    acc["coseno · log2 + z"] = an.knn_vote_eval(Dcos, y[base], y[q])
    acc["L2 · log2 + z"] = an.knn_vote_eval(np.sqrt(an.sq_dists(Z[q], Z[base])), y[base], y[q])
    t0 = time.perf_counter()
    acc["L1 · log2 + z"] = an.knn_vote_eval(an.l1_dists(Z[q], Z[base]), y[base], y[q])
    log(f"L1 listo en {time.perf_counter() - t0:.0f} s")
    ang_all = np.degrees(np.arccos(np.clip(1 - Dcos ** 2 / 2, -1, 1)))  # ángulo a cada paciente de la base

    # ángulo por rango de vecino
    srt = np.sort(ang_all, axis=1)
    rank = {"p25": np.quantile(srt[:, :100], .25, axis=0), "p50": np.quantile(srt[:, :100], .5, axis=0),
            "p75": np.quantile(srt[:, :100], .75, axis=0), "mediana_todos": float(np.median(srt))}
    top10 = np.argsort(ang_all, axis=1)[:, :10]
    del Z

    for nombre, kw in {"coseno · escala original + z": dict(transform="as_is"),
                       "coseno · escala original": dict(transform="as_is", zscore=False)}.items():
        log(nombre)
        Zv, _ = an.fit_transform(X, allp, **kw)
        Uv = an.unit_rows(Zv)
        acc[nombre] = an.knn_vote_eval(np.sqrt(an.sq_dists(Uv[q], Uv[base])), y[base], y[q])
        del Zv, Uv
    out["exactitud"] = {k: {kk: v[kk] for kk in ("k1", "k5", "k10")} for k, v in acc.items()}

    # 2. Sketch frente al original (ángulo real, proyección aleatoria y SimHash)
    log("sketch")
    Z, _ = an.fit_transform(X, allp, transform="log2")
    Om = an.rp_matrix(Z.shape[1], K, 123)
    P = Z @ Om
    del Z
    Pu = an.unit_rows(P)
    rng = np.random.default_rng(1)
    qi, bi = [], []
    for r, i in enumerate(q):
        near = base[top10[r]]
        far = rng.choice(base, 10, replace=False)
        for j in np.concatenate([near, far]):
            qi.append(i)
            bi.append(j)
    qi, bi = np.array(qi), np.array(bi)
    true = np.degrees(np.arccos(np.clip((U[qi] * U[bi]).sum(1), -1, 1)))
    est_rp = np.degrees(np.arccos(np.clip((Pu[qi] * Pu[bi]).sum(1), -1, 1)))
    est_sh = 180 * ((P[qi] > 0) != (P[bi] > 0)).mean(1)
    near_mask = np.tile(np.r_[np.ones(10, bool), np.zeros(10, bool)], len(q))
    out["sketch"] = {
        "k": K,
        "de_error_rp_grados": float(np.std(est_rp - true)),
        "de_error_simhash_grados": float(np.std(est_sh - true)),
        "de_error_rp_vecinos": float(np.std((est_rp - true)[near_mask])),
        "de_error_simhash_vecinos": float(np.std((est_sh - true)[near_mask])),
        "angulo_vecinos_1_10_mediano": [float(rank["p50"][0]), float(rank["p50"][9])],
        "angulo_vecino_30_mediano": float(rank["p50"][29]),
        "angulo_mediana_base": rank["mediana_todos"],
    }
    np.savez(ROOT / "results" / "analisis" / "extra_arrays.npz", true=true, rp=est_rp, sh=est_sh,
             near=near_mask, rank_p25=rank["p25"], rank_p50=rank["p50"], rank_p75=rank["p75"])
    (ROOT / "results" / "analisis" / "extra.json").write_text(json.dumps(an.public(out), indent=1,
                                                                        ensure_ascii=False), encoding="utf-8")
    log(json.dumps(an.public(out["sketch"]), ensure_ascii=False))

    # 3. t-SNE de la cohorte con A3
    log("t-SNE")
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    Z50 = PCA(n_components=50, random_state=0).fit_transform(U)
    T = TSNE(n_components=2, perplexity=30, init="pca", random_state=0, learning_rate="auto").fit_transform(Z50)
    with (ROOT / "results" / "mapa" / "tsne_a3.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tipo", "tsne1", "tsne2"])
        for t, (a, b) in zip(y, T):
            w.writerow([t, f"{a:.3f}", f"{b:.3f}"])
    log("listo")


if __name__ == "__main__":
    main()
