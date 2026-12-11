"""Ruido de los vecinos dentro de un radio: precisión, cobertura y F1 según el radio (ángulo).

    python scripts/analisis_radio.py

Por lotes de consultas (poca memoria). Para cada consulta se cuentan, en cada radio, los pacientes de la base
dentro del radio con su mismo tipo de cáncer (aciertos) y de otro tipo (ruido). Salida: ``results/analisis/radio.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcgaknn import analisis as an  # noqa: E402

RADIOS = np.arange(20, 101, 2.0)  # grados
LOTE = 100


def main() -> None:
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    allp = np.arange(y.size)
    q = an.query_sample(y, 1000, seed=0)
    base = np.setdiff1d(allp, q)
    Z, _ = an.fit_transform(X, allp, transform="log2")
    U = an.unit_rows(Z)
    del Z, X
    Ub, yb, yq = U[base], y[base], y[q]
    tot_tipo = {t: int((yb == t).sum()) for t in np.unique(yb)}
    mismos = np.zeros(RADIOS.size)   # vecinos del mismo tipo dentro del radio (suma sobre consultas)
    otros = np.zeros(RADIOS.size)    # vecinos de otro tipo
    sin_vecinos = np.zeros(RADIOS.size)
    cobertura = np.zeros(RADIOS.size)  # suma de (mismos / total del tipo en la base)
    por_tipo = {}
    for i in range(0, q.size, LOTE):
        Uq = U[q[i:i + LOTE]]
        ang = np.degrees(np.arccos(np.clip(Uq @ Ub.T, -1, 1)))
        for j in range(ang.shape[0]):
            m = yb == yq[i + j]
            a_m, a_o = np.sort(ang[j, m]), np.sort(ang[j, ~m])
            c_m = np.searchsorted(a_m, RADIOS, side="right")
            c_o = np.searchsorted(a_o, RADIOS, side="right")
            mismos += c_m
            otros += c_o
            sin_vecinos += (c_m + c_o) == 0
            cobertura += c_m / tot_tipo[yq[i + j]]
        print(i + LOTE, flush=True)
    n = q.size
    prec = mismos / np.maximum(mismos + otros, 1)
    cob = cobertura / n
    f1 = 2 * prec * cob / np.maximum(prec + cob, 1e-9)
    out = {"consultas": int(n), "radios_grados": RADIOS.tolist(),
           "vecinos_prom": ((mismos + otros) / n).tolist(), "mismos_prom": (mismos / n).tolist(),
           "ruido_prom": (otros / n).tolist(), "precision": prec.tolist(), "cobertura": cob.tolist(),
           "f1": f1.tolist(), "consultas_sin_vecinos": (sin_vecinos / n).tolist(),
           "mejor_radio_f1": float(RADIOS[int(np.argmax(f1))])}
    (ROOT / "results" / "analisis" / "radio.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("mejor radio (F1):", out["mejor_radio_f1"])


if __name__ == "__main__":
    main()
