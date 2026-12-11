"""Figuras de cómo se ven los datos en las cubetas (sin métricas de rendimiento).

    python scripts/figuras_teoria_cubetas.py --src <src de origin/testing> --processed <processed/>

Solo validación (base = train). Salida: ``results/figures/cub_cortes.png`` (dos bits cortan el espacio),
``results/figures/cub_recuperar.png`` (en qué tablas cae cada vecino real de una consulta) y
``results/analisis/cubetas_teoria.json``.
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
ROSA, VINO, GRIS, NEGRO = "#d4316d", "#761237", "#cfc6bf", "#222222"
TIPOS = [("BRCA", "#1f77b4"), ("LGG", "#7f7f7f"), ("LAML", "#d62728"), ("KIRC", "#2ca02c"), ("SKCM", "#ff7f0e"), ("PRAD", "#9467bd")]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--processed", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(a.src))
    from tcgaknn import experimento_streaming as ex  # noqa: E402
    from tcgaknn.algoritmos.coseno.lsh import band_codes  # noqa: E402

    plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                         "axes.spines.top": False, "axes.spines.right": False})
    data = ex._phase(a.processed, "val", verify_hash=False)
    base, q, lab = data["order"], data["query"], data["labels"]
    n = base.size
    yb = lab[base]
    out: dict = {}

    # ---- 1. dos bits cortan el espacio: 2 proyecciones aleatorias = 4 cubetas
    Yn = data["Y"][base][:, :2] / np.sqrt(data["sq"][base])[:, None]
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    otros = ~np.isin(yb, [t for t, _ in TIPOS])
    ax.scatter(Yn[otros, 0], Yn[otros, 1], s=8, color=GRIS, label="otros 27 tipos")
    for t, c in TIPOS:
        m = yb == t
        ax.scatter(Yn[m, 0], Yn[m, 1], s=14, color=c, label=t)
    ax.axhline(0, color=NEGRO, lw=3)
    ax.axvline(0, color=NEGRO, lw=3)
    lim = np.percentile(np.abs(Yn), 99.5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    cuad = {}
    for sx, sy, nombre in ((1, 1, "11"), (-1, 1, "01"), (1, -1, "10"), (-1, -1, "00")):
        m = (np.sign(Yn[:, 0]) == sx) & (np.sign(Yn[:, 1]) == sy)
        cuad[nombre] = int(m.sum())
        ax.text(sx * lim * .96, sy * lim * .93, f"{nombre}\n{m.sum():,} pac.".replace(",", "."), ha="right" if sx > 0 else "left",
                va="top" if sy > 0 else "bottom", fontsize=21, fontweight="bold")
    ax.set_xlabel("dirección aleatoria 1 (bit 1: + o −)")
    ax.set_ylabel("dirección aleatoria 2 (bit 2)")
    ax.legend(frameon=True, facecolor="white", edgecolor="none", framealpha=.9, loc="center left", bbox_to_anchor=(1.0, .5), fontsize=19,
              markerscale=2)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_cortes.png", dpi=120)
    plt.close(fig)
    out["cuadrantes"] = cuad
    print("ok cub_cortes", cuad)

    # ---- 2. en qué tablas cae cada vecino real de una consulta (16 × 6)
    L, r = 16, 6
    truth, _, _ = ex._truth(data, n, 10, "cosine")
    S = np.asarray(data["G"][:, :n], dtype=np.float32) / (np.sqrt(data["sq"][q])[:, None] * np.sqrt(data["sq"][base])[None, :])
    codes_b = band_codes(data["Y"][base, : L * r] >= 0, L, r)
    codes_q = band_codes(data["Y"][q, : L * r] >= 0, L, r)
    # consulta de ejemplo: BRCA cuyo 10.º vecino es "típico" (mediana de cobertura 16x6)
    cand_q = np.flatnonzero(yb[truth[:, 0]] == "BRCA")  # consultas cuyo vecino 1 es BRCA
    cov = np.array([np.mean(np.any(codes_b[truth[i]] == codes_q[i][None, :], axis=1)) for i in range(q.size)])
    elegibles = [i for i in cand_q if lab[q][i] == "BRCA" and .8 <= cov[i] <= .9]
    qi = int(elegibles[0] if elegibles else cand_q[0])
    vec = truth[qi]
    hits = (codes_b[vec] == codes_q[qi][None, :])  # (10, L)
    ang = np.degrees(np.arccos(np.clip(S[qi, vec], -1, 1)))
    order = np.argsort(ang)
    hits, ang, vec = hits[order], ang[order], vec[order]
    union = np.zeros(n, dtype=bool)
    for t in range(L):
        union |= codes_b[:, t] == codes_q[qi, t]
    tam = [int((codes_b[:, t] == codes_q[qi, t]).sum()) for t in range(L)]
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    ax.imshow(hits, aspect="auto", cmap="gray_r", interpolation="nearest")
    ax.set_xticks(range(L), [str(t + 1) for t in range(L)], fontsize=17)
    ax.set_yticks(range(10), [f"{vv:.0f}°" for vv in ang], fontsize=18)
    ax.set_xlabel("tabla (negro = el vecino cae en la misma cubeta que el paciente)")
    ax.set_ylabel("vecino real y su ángulo")
    for i in range(10):
        ax.text(L - .35, i, f"  {int(hits[i].sum())} de {L}", va="center", fontsize=18, color=ROSA, fontweight="bold")
    ax.set_xlim(-.5, L + 1.6)
    ax.set_xticks(ax.get_xticks()[:L])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "cub_recuperar.png", dpi=120)
    plt.close(fig)
    out["ejemplo_recuperar"] = {"tipo": str(lab[q][qi]), "angulos_vecinos": ang.tolist(),
                                "tablas_por_vecino": hits.sum(1).astype(int).tolist(),
                                "vecinos_en_alguna_tabla": int(np.any(hits, axis=1).sum()),
                                "candidatos": int(union.sum()), "frac_base": float(union.mean()),
                                "tamano_cubeta_por_tabla": tam}
    print("ok cub_recuperar", out["ejemplo_recuperar"])
    (ROOT / "results" / "analisis" / "cubetas_teoria.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
