"""Figuras de lo que consiguen los autores del paper base (TCGA Pan-Cancer, Nature Genetics 2013).

    python scripts/figuras_paper.py

Datos: Tabla 1 del paper (congelamiento de datos del 21/12/2012; nº de muestras tumorales únicas por tipo y
plataforma). Salida: ``results/figures/paper_*.png`` y ``results/paper/tabla1.csv``.
Sirven para compararlos después con nuestra cohorte (PanCanAtlas: 33 tipos, 9.227 pacientes con expresión).
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO, GRIS = "#d4316d", "#761237", "#9b8f86"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "axes.spines.top": False, "axes.spines.right": False})
miles = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))

PLAT = ["RPPA", "Metilación", "N.º de copias", "Mutaciones", "miRNA", "Expresión"]
# Tabla 1 del paper (columnas en este orden)
T1 = {
    "LUSC": [195, 358, 345, 178, 332, 227], "READ": [130, 162, 164, 69, 143, 71],
    "GBM": [214, 405, 578, 290, 501, 495], "LAML": [None, 194, 198, 197, 187, 179],
    "HNSC": [212, 310, 310, 277, 309, 303], "BLCA": [54, 126, 126, 99, 121, 96],
    "KIRC": [423, 457, 457, 417, 442, 431], "UCEC": [200, 512, 511, 248, 497, 333],
    "LUAD": [237, 431, 357, 229, 365, 355], "OV": [332, 592, 577, 316, 454, 581],
    "BRCA": [408, 888, 887, 772, 870, 817], "COAD": [269, 420, 422, 155, 407, 192],
}
TOTAL = [2674, 4855, 4932, 3247, 4628, 4080]


def main() -> None:
    (ROOT / "results" / "paper").mkdir(parents=True, exist_ok=True)
    with (ROOT / "results" / "paper" / "tabla1.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["tipo"] + PLAT)
        for k, v in T1.items():
            w.writerow([k] + ["" if x is None else x for x in v])
        w.writerow(["Total"] + TOTAL)
    fig_dir = ROOT / "results" / "figures"

    # 1. Muestras de expresión por tipo (lo que usa nuestro análisis)
    orden = sorted(T1, key=lambda k: T1[k][5])
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    y = np.arange(len(orden))
    ax.barh(y, [T1[k][5] for k in orden], color=ROSA, height=.7)
    ax.set_yticks(y, orden)
    for yi, k in zip(y, orden):
        ax.text(T1[k][5] + 12, yi, str(T1[k][5]), va="center", fontsize=19)
    ax.set_xlim(0, 1000)
    ax.set_xlabel("muestras con expresión génica")
    fig.tight_layout()
    fig.savefig(fig_dir / "paper_tipos.png", dpi=120)
    plt.close(fig)

    # 2. Muestras por plataforma (total del paper)
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    idx = np.argsort(TOTAL)
    y = np.arange(len(PLAT))
    ax.barh(y, [TOTAL[i] for i in idx], color=[ROSA if PLAT[i] == "Expresión" else VINO for i in idx], height=.7)
    ax.set_yticks(y, [PLAT[i] for i in idx])
    for yi, i in zip(y, idx):
        ax.text(TOTAL[i] + 80, yi, f"{TOTAL[i]:,}".replace(",", "."), va="center", fontsize=19)
    ax.set_xlim(0, 6600)
    ax.set_xlabel("muestras tumorales (12 tipos)")
    ax.xaxis.set_major_formatter(miles)
    fig.tight_layout()
    fig.savefig(fig_dir / "paper_plataformas.png", dpi=120)
    plt.close(fig)

    # 3. Ambas juntas, para la diapositiva (dos paneles con letra grande)
    fig, axs = plt.subplots(1, 2, figsize=(13.33, 6.2))
    ax = axs[0]
    y = np.arange(len(orden))
    ax.barh(y, [T1[k][5] for k in orden], color=ROSA, height=.7)
    ax.set_yticks(y, orden)
    for yi, k in zip(y, orden):
        ax.text(T1[k][5] + 12, yi, str(T1[k][5]), va="center", fontsize=19)
    ax.set_xlim(0, 1000)
    ax.set_xlabel("muestras con expresión génica\npor tipo de tumor")
    ax = axs[1]
    y = np.arange(len(PLAT))
    ax.barh(y, [TOTAL[i] for i in idx], color=[ROSA if PLAT[i] == "Expresión" else VINO for i in idx], height=.7)
    ax.set_yticks(y, [PLAT[i] for i in idx])
    for yi, i in zip(y, idx):
        ax.text(TOTAL[i] + 80, yi, f"{TOTAL[i]:,}".replace(",", "."), va="center", fontsize=19)
    ax.set_xlim(0, 6800)
    ax.set_xlabel("muestras por plataforma\n(12 tipos juntos)")
    ax.xaxis.set_major_formatter(miles)
    fig.tight_layout()
    fig.savefig(fig_dir / "paper_resultados.png", dpi=120)
    plt.close(fig)
    print("listo")


if __name__ == "__main__":
    main()
