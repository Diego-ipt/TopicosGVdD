"""Figura de hallazgos del paper base (ng.2764): alteraciones compartidas entre órganos distintos.

    python scripts/figuras_paper_hallazgos.py

Datos: texto del paper (sección "Analysis across tumor types"). Salida: ``results/figures/paper_hallazgos.png``.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO = "#d4316d", "#761237"
FILAS = [("TP53 mutado", "ovario seroso · endometrio seroso · mama basal-like"),
         ("HER2 (ERBB2) alterado", "glioblastoma · gástrico · endometrio · vejiga · pulmón"),
         ("BRCA1/BRCA2 inactivado", "ovario seroso · mama basal-like"),
         ("Microsatélites inestables", "colon · endometrio"),
         ("Ultramutación (POLE)", "colon · endometrio"),
         ("Firma «escamosa» común", "cabeza y cuello · pulmón · cuello uterino · vejiga")]
fig, ax = plt.subplots(figsize=(13.33, 6.2))
ax.set_xlim(0, 13.33)
ax.set_ylim(0, 6.2)
ax.axis("off")
ax.text(.1, 5.85, "alteración compartida", fontsize=20, color=VINO, fontweight="bold", va="center")
ax.text(5.3, 5.85, "tumores de distintos órganos donde aparece", fontsize=20, color=VINO, fontweight="bold", va="center")
for i, (a, b) in enumerate(FILAS):
    y = 5.0 - i * .85
    ax.add_patch(plt.Rectangle((.0, y - .33), 13.3, .66, color=ROSA if i % 2 == 0 else "#f3c9d9", alpha=.18, lw=0))
    ax.text(.1, y, a, fontsize=20, fontweight="bold", va="center")
    ax.text(5.3, y, b, fontsize=20, va="center")
fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
fig.savefig(ROOT / "results" / "figures" / "paper_hallazgos.png", dpi=120)
