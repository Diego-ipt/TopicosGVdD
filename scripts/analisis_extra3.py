"""Acierto del k-NN exacto con distancia L1 sobre las mismas 1.000 consultas de ``analisis_preliminar.py``.

    python scripts/analisis_extra3.py

Así coseno, L2, L1 y las variantes de escala se comparan sobre idénticas consultas.
Salida: ``results/analisis/extra3.json``.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from tcgaknn import analisis as an  # noqa: E402


def main() -> None:
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    allp = np.arange(y.size)
    q = an.query_sample(y, 1000, seed=0)
    base = np.setdiff1d(allp, q)
    Z, _ = an.fit_transform(X, allp, transform="log2")
    t0 = time.perf_counter()
    r = an.knn_vote_eval(an.l1_dists(Z[q], Z[base]), y[base], y[q], ks=(1, 5, 10))
    out = {"consultas": int(q.size), "L1 · log2 + z": {k: r[k] for k in ("k1", "k5", "k10")},
           "segundos": time.perf_counter() - t0}
    (ROOT / "results" / "analisis" / "extra3.json").write_text(json.dumps(an.public(out), indent=1,
                                                                         ensure_ascii=False), encoding="utf-8")
    print(json.dumps(an.public(out), ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
