"""Figura: precisión, cobertura y F1 según el radio (results/analisis/radio.json) -> results/figures/pres_radio.png"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
ROSA, VINO, GRIS = "#d4316d", "#761237", "#9b8f86"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "axes.spines.top": False, "axes.spines.right": False})
d = json.load(open(ROOT / "results" / "analisis" / "radio.json"))
r = d["radios_grados"]
fig, ax = plt.subplots(figsize=(13.33, 6.2))
import numpy as np
prec = [100 * p if n > 0 else np.nan for p, n in zip(d["precision"], d["vecinos_prom"])]
ax.plot(r, prec, color=ROSA, lw=5, label="aciertos (mismo tipo)")
ax.plot(r, [100 * v for v in d["cobertura"]], color=GRIS, lw=5, label="cobertura de su tipo")
ax.plot(r, [100 * v for v in d["f1"]], color=VINO, lw=5, ls="--", label="equilibrio")
b = d["mejor_radio_f1"]
ax.axvline(b, color="black", lw=2, ls=":")
ax.text(b - 1, 6, f"mejor radio ≈ {b:.0f}°", fontsize=21, ha="right")
ax.set_xlabel("radio de búsqueda (ángulo al paciente consultado, °)")
ax.set_ylabel("%")
ax.set_xlim(30, 100)
ax.set_ylim(0, 102)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5, 1.0), ncol=3, fontsize=20)
fig.tight_layout()
fig.savefig(ROOT / "results" / "figures" / "pres_radio.png", dpi=120)
