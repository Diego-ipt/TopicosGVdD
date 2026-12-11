"""Versión de la figura de la diapositiva 7 con el radio en las unidades reales de cada distancia.

    python scripts/figura_radio_medidas_abs.py

Lee ``results/analisis/radio_medidas.json`` (150 consultas estratificadas, el mismo de la diapositiva) y dibuja
precisión, cobertura y consultas sin vecinos contra el radio ABSOLUTO: grados para el coseno y unidades de
z-score (L2 y L1) para euclidiana y Manhattan, cada panel con su propio rango. Arriba de cada panel se indica
el radio relativo a la distancia mediana. Escribe ``results/figures/pres_radio_medidas_abs.png``.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
COLORS = {"precision": "#d4316d", "cobertura": "#9b8f86", "sin_vecinos": "#477db5"}
UNID = {"coseno": "grados", "euclidiana": "unidades de z-score (L2)", "manhattan": "unidades de z-score (L1)"}
plt.rcParams.update({"font.size": 13, "axes.spines.top": False, "axes.spines.right": False})

d = json.load(open(ROOT / "results" / "analisis" / "radio_medidas.json", encoding="utf-8"))
rel = np.array(d["radios_rel"])
fig, axs = plt.subplots(1, 3, figsize=(16, 5.6))
for ax, (clave, nombre) in zip(axs, (("coseno", "Coseno"), ("euclidiana", "Euclidiana"), ("manhattan", "Manhattan"))):
    r = d[clave]
    esc = 180 / np.pi if clave == "coseno" else 1.0
    med = r["mediana"] * esc
    x = rel * med
    best = int(np.argmax(r["f1"]))
    gr = "°" if clave == "coseno" else ""
    ax.plot(x, 100 * np.array(r["precision"]), color=COLORS["precision"], lw=2.8, label="Precisión entre vecinos hallados")
    ax.plot(x, 100 * np.array(r["cobertura"]), color=COLORS["cobertura"], lw=2.8, label="Cobertura del mismo tipo")
    ax.plot(x, 100 * np.array(r["sin_vecinos"]), color=COLORS["sin_vecinos"], lw=2.8, label="Consultas sin vecinos")
    ax.axvline(x[best], color="black", lw=1.4, ls=":")
    ax.annotate(f"mejor radio\n{x[best]:,.1f}{gr}", (x[best], 55), fontsize=11, ha="left",
                xytext=(5, 0), textcoords="offset points")
    ax.set_xlim(x[0], x[-1])
    ax.set_ylim(-2, 102)
    ax.set_title(f"{nombre} (mediana = {med:,.1f}{gr})")
    ax.set_xlabel(f"Radio de búsqueda en {UNID[clave]}")
    sec = ax.secondary_xaxis("top", functions=(lambda v, m=med: v / m, lambda r_, m=med: r_ * m))
    sec.set_xlabel("radio / distancia mediana", fontsize=10)
    ax.grid(axis="y", alpha=.2)
axs[0].set_ylabel("Porcentaje (%)")
h, lab = axs[0].get_legend_handles_labels()
fig.legend(h, lab, frameon=False, loc="lower center", ncol=3, fontsize=11)
fig.suptitle("Radio de búsqueda en las unidades de cada distancia (150 consultas estratificadas)")
fig.tight_layout(rect=(0, 0.06, 1, 0.97))
fig.savefig(ROOT / "results" / "figures" / "pres_radio_medidas_abs.png", dpi=140)
print("listo")
