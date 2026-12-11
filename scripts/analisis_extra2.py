"""Acierto del k-NN exacto con 2.000 consultas (más estable que 300) para distancia y escala.

    python scripts/analisis_extra2.py

Salida: ``results/analisis/extra2.json`` con exactitud (k = 5) y error estándar binomial por configuración.
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcgaknn import analisis as an  # noqa: E402

N_Q = 2000


def log(m: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def main() -> None:
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    allp = np.arange(y.size)
    q = an.query_sample(y, N_Q, seed=1)
    base = np.setdiff1d(allp, q)
    out = {"consultas": int(q.size), "base": int(base.size), "exactitud_k5": {}}

    def anota(nombre: str, D: np.ndarray) -> None:
        r = an.knn_vote_eval(D, y[base], y[q], ks=(1, 5, 10))
        p = r["k5"]["exactitud"]
        out["exactitud_k5"][nombre] = {"exactitud": p, "ee": math.sqrt(p * (1 - p) / q.size), "k1": r["k1"]["exactitud"]}
        log(f"{nombre}: {p:.3f}")

    for nombre, kw, euclid in (("coseno · log2 + z", dict(transform="log2"), True),
                               ("coseno · escala original + z", dict(transform="as_is"), False),
                               ("coseno · escala original", dict(transform="as_is", zscore=False), False)):
        Z, _ = an.fit_transform(X, allp, **kw)
        U = an.unit_rows(Z)
        anota(nombre, np.sqrt(an.sq_dists(U[q], U[base])))
        if euclid:
            anota("L2 · log2 + z", np.sqrt(an.sq_dists(Z[q], Z[base])))
        del Z, U
    (ROOT / "results" / "analisis" / "extra2.json").write_text(json.dumps(an.public(out), indent=1,
                                                                         ensure_ascii=False), encoding="utf-8")
    log("listo")


if __name__ == "__main__":
    main()
