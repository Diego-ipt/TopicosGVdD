"""Ruido dentro de un radio para las 3 mejores distancias (coseno, euclidiana, Manhattan), mismas consultas.

    python scripts/analisis_radio_medidas.py

Radio relativo = radio / distancia mediana entre pacientes (para poder comparar medidas). Consultas por lotes y L1 por
bloques de la base (memoria baja). Salida: ``results/analisis/radio_medidas.json``.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcgaknn import analisis as an  # noqa: E402

N_Q = 150
REL = np.linspace(0.30, 1.10, 41)


def l1_fila(q: np.ndarray, B: np.ndarray, bloque: int = 400) -> np.ndarray:
    out = np.empty(B.shape[0], dtype=np.float32)
    for a in range(0, B.shape[0], bloque):
        out[a:a + bloque] = np.abs(B[a:a + bloque] - q).sum(1)
    return out


def main() -> None:
    d = an.load_cache(ROOT / "data" / "analisis")
    X, y = d["X"], d["y"]
    allp = np.arange(y.size)
    q = an.query_sample(y, N_Q, seed=0)
    base = np.setdiff1d(allp, q)
    Z, _ = an.fit_transform(X, allp, transform="log2")
    Z = Z.astype(np.float32, copy=False)
    del X
    U = an.unit_rows(Z)
    Zb, Ub, yb, yq = Z[base], U[base], y[base], y[q]
    tot = {t: int((yb == t).sum()) for t in np.unique(yb)}
    nb = (Zb ** 2).sum(1)
    res = {}
    for nombre in ("coseno", "euclidiana", "manhattan"):
        D = np.empty((q.size, base.size), dtype=np.float32)
        for i in range(q.size):
            if nombre == "coseno":
                D[i] = np.arccos(np.clip(Ub @ U[q[i]], -1, 1))
            elif nombre == "euclidiana":
                D[i] = np.sqrt(np.maximum(nb + (Z[q[i]] ** 2).sum() - 2 * (Zb @ Z[q[i]]), 0))
            else:
                D[i] = l1_fila(Z[q[i]], Zb)
        med = float(np.median(D))
        R = REL * med
        mis = np.zeros(R.size); otr = np.zeros(R.size); cob = np.zeros(R.size); sin = np.zeros(R.size)
        for i in range(q.size):
            m = yb == yq[i]
            cm = np.searchsorted(np.sort(D[i, m]), R, side="right")
            co = np.searchsorted(np.sort(D[i, ~m]), R, side="right")
            mis += cm; otr += co; sin += (cm + co) == 0; cob += cm / tot[yq[i]]
        prec = np.where(mis + otr > 0, mis / np.maximum(mis + otr, 1), np.nan)
        cobn = cob / q.size
        f1 = 2 * np.nan_to_num(prec) * cobn / np.maximum(np.nan_to_num(prec) + cobn, 1e-9)
        res[nombre] = {"mediana": med, "precision": prec.tolist(), "cobertura": cobn.tolist(), "f1": f1.tolist(),
                       "vecinos_prom": ((mis + otr) / q.size).tolist(), "sin_vecinos": (sin / q.size).tolist(),
                       "mejor_rel": float(REL[int(np.argmax(f1))]), "mejor_f1": float(f1.max())}
        print(nombre, "mejor radio rel", res[nombre]["mejor_rel"], "F1", round(res[nombre]["mejor_f1"], 3), flush=True)
        del D
    (ROOT / "results" / "analisis" / "radio_medidas.json").write_text(
        json.dumps({"consultas": int(q.size), "radios_rel": REL.tolist(), **res}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
