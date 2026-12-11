"""Cubetas del LSH p-estable (E2LSH): proyección de los pacientes sobre una dirección gaussiana cortada en celdas de ancho w.

    python scripts/figura_pestable.py --src <src de origin/testing> --processed <processed/> --frozen <configuraciones_congeladas.json>

Solo validación. Salida: ``results/figures/cub_pestable.png`` y ``results/analisis/pestable.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO, GRIS, NEGRO = "#d4316d", "#761237", "#9b8f86", "#222222"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    ap.add_argument("--frozen", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from tcgaknn import experimento_streaming as ex  # noqa: E402

    plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "axes.spines.top": False, "axes.spines.right": False})
    data = ex._phase(a.processed, "val", verify_hash=False)
    base, q = data["order"], data["query"]
    n = base.size
    w = [b["w_reference"] for b in json.load(open(a.frozen)) ["selected_by_size"] if b["n"] == n][0]["e2lsh_p2"]
    truth, _, _ = ex._truth(data, n, 10, "cosine")
    Pb = ex._stable_projected(data, base, 2, 1, 0, 1)[:, 0]
    Pq = ex._stable_projected(data, q, 2, 1, 0, 1)[:, 0]
    beta = np.random.default_rng(2026).uniform(0, w)
    cb = np.floor((Pb + beta) / w).astype(int)
    cq = np.floor((Pq + beta) / w).astype(int)
    lab = data["labels"]
    qi = int(np.flatnonzero(lab[q] == "BRCA")[0])
    c0 = cq[qi]
    mismo = cb == c0
    vec = truth[qi]
    en_celda_vecinos = float(np.mean(cb[vec] == c0))
    # cobertura de vecinos reales con una sola función, promedio sobre consultas
    cov1 = float(np.mean([np.mean(cb[truth[i]] == cq[i]) for i in range(q.size)]))
    frac1 = float(np.mean([np.mean(cb == cq[i]) for i in range(q.size)]))
    celdas = np.arange(np.floor((Pb.min() + beta) / w), np.floor((Pb.max() + beta) / w) + 2)
    bordes = celdas * w - beta
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    ax.hist(Pb, bins=np.linspace(Pb.min(), Pb.max(), 120), color=GRIS, alpha=.8)
    for bd in bordes:
        if Pb.min() <= bd <= Pb.max():
            ax.axvline(bd, color=NEGRO, lw=2, ls="--")
    lo, hi = bordes[np.searchsorted(bordes, Pq[qi]) - 1], bordes[np.searchsorted(bordes, Pq[qi])]
    ax.axvspan(lo, hi, color=ROSA, alpha=.25)
    ymax = ax.get_ylim()[1]
    ax.plot(Pb[vec], np.full(vec.size, ymax * .06), "o", color=VINO, ms=13, label="sus 10 vecinos reales")
    ax.plot([Pq[qi]], [ymax * .06], "*", color=ROSA, ms=30, label="paciente consultado")
    ax.text((lo + hi) / 2, ymax * .93, "su cubeta", ha="center", fontsize=22, color=ROSA, fontweight="bold",
            bbox=dict(fc="white", ec="none", alpha=.9, pad=2))
    ax.set_xlabel("valor de la proyección (cada franja es una cubeta)")
    ax.set_ylabel("pacientes")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=.95, loc="upper right", fontsize=19)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_pestable.png", dpi=120)
    out = {"w": float(w), "n_celdas": int(celdas.size - 1), "frac_base_en_su_celda_ejemplo": float(mismo.mean()),
           "vecinos_en_su_celda_ejemplo": en_celda_vecinos, "cobertura_vecinos_una_funcion": cov1,
           "frac_base_una_funcion": frac1}
    (ROOT / "results" / "analisis" / "pestable.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
