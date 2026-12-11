"""Figuras explicativas para la presentación (segunda tanda): conceptos y comparaciones.

    python scripts/figuras_presentacion_2.py

Las figuras conceptuales no necesitan datos. Las demás usan ``results/analisis/extra*.{json,npz}`` y
``results/mapa/tsne_a3.csv`` (los genera ``scripts/analisis_extra.py``); si faltan, se omiten.
Salida: ``results/figures/pres_*.png`` (13,33 × 6 pulgadas, letra ≥ 20 pt).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, FancyBboxPatch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
ROSA, VINO, GRIS = "#d4316d", "#761237", "#9b8f86"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "legend.fontsize": 19, "axes.spines.top": False, "axes.spines.right": False})
coma = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))


def fmt(v: float, d: int = 2) -> str:
    return f"{v:.{d}f}".replace(".", ",")


def guardar(fig, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / nombre, dpi=120)
    plt.close(fig)


def distancia_concepto() -> None:
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    A, B = np.array([8.6, 2.2]), np.array([4.0, 5.0])
    for P, c, n in ((A, VINO, "Paciente A"), (B, ROSA, "Paciente B")):
        ax.annotate("", xy=P, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", color=c, lw=4, mutation_scale=28))
        ax.plot(*P, "o", color=c, ms=14)
    ax.text(A[0] + .15, A[1] - .35, "Paciente A", color=VINO, fontsize=24, fontweight="bold")
    ax.text(B[0] - .2, B[1] + .3, "Paciente B", color=ROSA, fontsize=24, fontweight="bold", ha="center")
    ax.plot(*zip(A, B), "--", color="black", lw=2.5)
    m = (A + B) / 2
    ax.text(m[0] + .35, m[1] + .35, "distancia euclidiana\n(qué tan lejos están)", fontsize=22, ha="left")
    th1, th2 = np.degrees(np.arctan2(A[1], A[0])), np.degrees(np.arctan2(B[1], B[0]))
    ax.add_patch(Arc((0, 0), 4.6, 4.6, theta1=th1, theta2=th2, color=GRIS, lw=4))
    ax.text(2.6, 1.5, "ángulo θ", fontsize=22, color="#5c534d", fontweight="bold")
    ax.text(0.15, -0.95, "coseno: compara solo el patrón de genes (el ángulo), no la intensidad total",
            fontsize=21, color="#5c534d")
    ax.set_xlim(-.3, 10.5)
    ax.set_ylim(-1.3, 6.3)
    ax.set_xlabel("expresión del gen 1")
    ax.set_ylabel("expresión del gen 2")
    ax.set_xticks([])
    ax.set_yticks([])
    guardar(fig, "pres_distancia_concepto.png")


def proyeccion_concepto() -> None:
    fig, ax = plt.subplots(figsize=(13.33, 6))
    ax.set_xlim(0, 13.33)
    ax.set_ylim(0, 6)
    ax.axis("off")
    cajas = [("Paciente", "20.531\nnúmeros", GRIS), ("× matriz\naleatoria Ω", "(20.531 × 256)", VINO),
             ("256\nnúmeros", "proyección", ROSA), ("solo el\nsigno", "+ / −", VINO), ("256\nbits", "SimHash", ROSA)]
    w, h, gap, x0, y0 = 2.25, 2.3, .4, .2, 2.7
    for i, (t, s, c) in enumerate(cajas):
        x = x0 + i * (w + gap)
        ax.add_patch(FancyBboxPatch((x, y0), w, h, boxstyle="round,pad=0.05,rounding_size=0.2", fc=c, ec="none"))
        ax.text(x + w / 2, y0 + h * .62, t, ha="center", va="center", color="white", fontsize=22,
                fontweight="bold", linespacing=1.15)
        ax.text(x + w / 2, y0 + h * .15, s, ha="center", va="center", color="white", fontsize=19)
        if i < len(cajas) - 1:
            ax.annotate("", xy=(x + w + gap - .04, y0 + h / 2), xytext=(x + w + .04, y0 + h / 2),
                        arrowprops=dict(arrowstyle="-|>", color="black", lw=3, mutation_scale=26))
    # llaves explicativas
    def llave(xa, xb, txt):
        ax.plot([xa, xa, xb, xb], [2.45, 2.2, 2.2, 2.45], color="black", lw=2.5)
        ax.text((xa + xb) / 2, 1.55, txt, ha="center", va="center", fontsize=21, linespacing=1.2)

    llave(x0 + (w + gap) * 1, x0 + (w + gap) * 2 + w, "las distancias entre pacientes\nse conservan casi iguales\n(Johnson–Lindenstrauss)")
    llave(x0 + (w + gap) * 3, x0 + (w + gap) * 4 + w, "32 bytes por paciente;\ncomparar = contar bits distintos")
    ax.text(6.66, 5.55, "Comprimir a cada paciente sin guardar los 20.531 genes", ha="center", fontsize=24,
            fontweight="bold", color=VINO)
    guardar(fig, "pres_proyeccion_concepto.png")


def mapa_a3() -> None:
    p = ROOT / "results" / "mapa" / "tsne_a3.csv"
    if not p.exists():
        return
    with p.open(encoding="utf-8") as f:
        filas = list(csv.DictReader(f))
    t = np.array([[float(r["tsne1"]), float(r["tsne2"])] for r in filas])
    tipo = np.array([r["tipo"] for r in filas])
    cmap = plt.get_cmap("tab20")
    fig, ax = plt.subplots(figsize=(13.33, 6.4))
    for i, k in enumerate(sorted(set(tipo))):
        m = tipo == k
        ax.scatter(t[m, 0], t[m, 1], s=4, color=cmap(i % 20), alpha=.7)
    for k in ["BRCA", "LGG", "KIRC", "THCA", "PRAD", "LUAD", "COAD/READ", "STAD", "ESCA", "LIHC", "OV", "SKCM"]:
        c = np.median(t[np.isin(tipo, k.split("/"))], axis=0)
        ax.text(c[0], c[1], k, fontsize=19, fontweight="bold", ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=.85))
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    guardar(fig, "pres_mapa_a3.png")


def omicas() -> None:
    om = [("Expresión génica", 79), ("miRNA", 79), ("Metilación 450K", 75), ("Vías celulares", 70),
          ("Metilación 27K", 69), ("Proteínas", 68), ("Mutaciones", 17), ("Al azar", 3)]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    y = np.arange(len(om))[::-1]
    ax.barh(y, [v for _, v in om], color=[ROSA, ROSA] + [VINO] * 4 + [GRIS, GRIS], height=.65)
    ax.set_yticks(y, [o for o, _ in om])
    for yi, (_, v) in zip(y, om):
        ax.text(v + 1.2, yi, f"{v} %", va="center", fontsize=22, fontweight="bold")
    ax.set_xlim(0, 100)
    ax.set_xlabel("% de los 5 pacientes más parecidos que tienen el mismo cáncer")
    guardar(fig, "pres_omicas.png")


def comparar_distancias(E: dict) -> None:
    # Mismas 1.000 consultas: analisis.json (coseno, L2, escalas) y extra3.json (L1)
    A1 = json.loads((ROOT / "results" / "analisis" / "analisis.json").read_text(encoding="utf-8"))
    ex = A1["F_separabilidad"]["knn_exacto"]
    p3 = ROOT / "results" / "analisis" / "extra3.json"
    L1 = json.loads(p3.read_text(encoding="utf-8"))["L1 · log2 + z"]["k5"]["exactitud"] if p3.exists() else None
    mapa = {"coseno · log2 + z": ex["log2+z coseno"]["k5"]["exactitud"], "L2 · log2 + z": ex["log2+z L2"]["k5"]["exactitud"],
            "L1 · log2 + z": L1, "coseno · escala original + z": ex["as_is+z coseno"]["k5"]["exactitud"],
            "coseno · escala original": ex["as_is coseno (sin z)"]["k5"]["exactitud"]}

    def val(k):
        return None if mapa[k] is None else 100 * mapa[k]

    orden = [("Coseno\nlog2 + z", "coseno · log2 + z", ROSA), ("Euclidiana\nlog2 + z", "L2 · log2 + z", ROSA),
             ("Manhattan\nlog2 + z", "L1 · log2 + z", ROSA), ("Coseno\noriginal + z", "coseno · escala original + z", GRIS),
             ("Coseno\noriginal", "coseno · escala original", GRIS)]
    orden = [(n, k, c, val(k)) for n, k, c in orden if val(k) is not None]
    fig, ax = plt.subplots(figsize=(13.33, 6))
    x = np.arange(len(orden))
    ax.bar(x, [o[3] for o in orden], color=[o[2] for o in orden], width=.62)
    ax.set_xticks(x, [o[0] for o in orden], fontsize=20)
    for xi, o in zip(x, orden):
        ax.text(xi, o[3] + 1.2, f"{o[3]:.0f} %", ha="center", fontsize=23, fontweight="bold")
    ax.set_ylim(0, 105)
    ax.set_ylabel("% de pacientes con el\ntipo bien predicho")
    guardar(fig, "pres_distancias_comp.png")


def sketch_vs_real(A: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    t, rp, sh = A["true"], A["rp"], A["sh"]
    ax.scatter(t, sh, s=7, color=ROSA, alpha=.35, label="SimHash (256 bits)")
    ax.scatter(t, rp, s=7, color=VINO, alpha=.35, label="Proyección aleatoria (256 números)")
    lo, hi = float(min(t.min(), rp.min(), sh.min())) - 2, float(max(t.max(), rp.max(), sh.max())) + 2
    ax.plot([lo, hi], [lo, hi], "k--", lw=2.5)
    ax.annotate("estimación perfecta", (62, 62), (84, 42), fontsize=20,
                arrowprops=dict(arrowstyle="->", color="black", lw=2))
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("ángulo real entre dos pacientes (°)")
    ax.set_ylabel("ángulo estimado\npor el sketch (°)")
    ax.legend(loc="upper left", frameon=False, markerscale=3)
    guardar(fig, "pres_sketch_vs_real.png")


def vecinos_ruido(A: dict, E: dict) -> None:
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    r = np.arange(1, 101)
    p25, p50, p75 = A["rank_p25"], A["rank_p50"], A["rank_p75"]
    ax.fill_between(r, p25, p75, color=ROSA, alpha=.25, label="mitad central de los pacientes")
    ax.plot(r, p50, color=ROSA, lw=5, label="paciente típico")
    err = E["sketch"]["de_error_simhash_vecinos"]
    ax.fill_between([0, 10.5], p50[9] - err, p50[9] + err, color=VINO, alpha=.3,
                    label=f"error del sketch (± {err:.0f}°) en el vecino 10")
    ax.axvline(10.5, color=GRIS, ls="--", lw=2)
    ax.text(12, 68.2, "los 10 vecinos que buscamos quedan a la izquierda", fontsize=20, color="#5c534d")
    ax.set_xlim(0, 100)
    ax.set_ylim(38, 72)
    ax.set_xlabel("vecino (1.º = el más parecido)")
    ax.set_ylabel("ángulo respecto al paciente (°)")
    ax.legend(loc="lower right", frameon=False)
    guardar(fig, "pres_vecinos_ruido.png")


def main() -> None:
    distancia_concepto()
    proyeccion_concepto()
    omicas()
    mapa_a3()
    pj, pn = ROOT / "results" / "analisis" / "extra.json", ROOT / "results" / "analisis" / "extra_arrays.npz"
    if pj.exists() and pn.exists():
        E = json.loads(pj.read_text(encoding="utf-8"))
        A = dict(np.load(pn))
        comparar_distancias(E)
        sketch_vs_real(A)
        vecinos_ruido(A, E)
    print("listo")


if __name__ == "__main__":
    main()
