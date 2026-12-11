"""Figuras legibles (≥20 pt, un panel) para las páginas 4–12 de la presentación final.

    python scripts/figuras_cubetas.py            # figuras de compresión/radio/dificultad (usa los resultados 017-018)
    python scripts/figuras_cubetas.py cubetas    # figuras de cubetas (usa results/analisis/cubetas.json)

Salida: ``results/figures/cub_*.png`` (13,33 × 6,2 pulgadas, 120 dpi).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "results" / "analisis"
FIG = ROOT / "results" / "figures"
ROSA, VINO, GRIS, NEGRO = "#d4316d", "#761237", "#9b8f86", "#222222"
plt.rcParams.update({"font.size": 22, "axes.labelsize": 22, "xtick.labelsize": 20, "ytick.labelsize": 20,
                     "legend.fontsize": 20, "axes.spines.top": False, "axes.spines.right": False})


def coma(x: float, dec: int = 1) -> str:
    return f"{x:.{dec}f}".replace(".", ",")


def guardar(fig, nombre: str) -> None:
    fig.tight_layout()
    fig.savefig(FIG / nombre, dpi=120)
    plt.close(fig)
    print("ok", nombre)


# --------------------------------------------------------------------------- páginas 4, 5, 6


def fig_perdida() -> None:
    d = pd.read_csv(AN / "radio_proyecciones_resumen.csv")
    d = d[(d["metrica"] == "coseno") & (d["N"] == 50)]
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    for esp, col, nom in (("simhash", ROSA, "SimHash (bits)"), ("rp", VINO, "Proyección aleatoria (números)")):
        s = d[d["espacio"] == esp].sort_values("m")
        y = 100 * s["dF1"].to_numpy()
        ax.plot(s["m"].to_numpy(), y, "-o", color=col, lw=5, ms=13, label=nom)
        for m, v in zip(s["m"], y):
            ax.annotate(coma(v), (m, v), textcoords="offset points", xytext=(0, 16 if esp == "simhash" else -36), ha="center",
                        fontsize=21, color=col, fontweight="bold")
    ax.set_xscale("log", base=2)
    ax.set_xticks([64, 256, 1024], ["64", "256", "1.024"])
    ax.set_xlabel("tamaño de la firma por paciente (m)")
    ax.set_ylabel("puntos de F1 que se pierden")
    ax.set_ylim(-3.2, 22)
    ax.set_yticks([0, 5, 10, 15, 20])
    ax.axhline(0, color=GRIS, lw=1.5)
    ax.legend(frameon=False, loc="upper right")
    guardar(fig, "cub_perdida_comprimir.png")


def fig_radio() -> None:
    d = json.loads((AN / "radio_proyecciones.json").read_text(encoding="utf-8"))
    partes = [p for p in d["partes"] if p["metrica"] == "coseno" and p["N"] == 50]
    rel = np.array(partes[0]["rel"])
    med = np.mean([next(e for e in p["espacios"] if e["espacio"] == "crudo")["mediana"] for p in partes])  # radianes
    grados = rel * np.degrees(med)

    def curva(esp: str, m: int | None) -> np.ndarray:
        return 100 * np.mean([next(e for e in p["espacios"] if e["espacio"] == esp and e["m"] == m)["f1_curva"]
                              for p in partes], axis=0)

    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    ax.plot(grados, curva("crudo", None), color=NEGRO, lw=6, label="perfil completo (20.311 genes)")
    ax.plot(grados, curva("simhash", 1024), color=ROSA, lw=4, label="SimHash, 1.024 bits")
    ax.plot(grados, curva("simhash", 64), color=ROSA, lw=4, ls="--", label="SimHash, 64 bits")
    ax.set_xlim(30, 100)
    ax.set_ylim(0, 75)
    ax.set_xlabel("radio de búsqueda (ángulo entre pacientes, °)")
    ax.set_ylabel("F1 (aciertos y cobertura)")
    ax.legend(frameon=False, loc="upper left")
    guardar(fig, "cub_radio_f1.png")


def fig_dificultad() -> pd.DataFrame:
    d = pd.read_csv(AN / "ext_causas_por_tipo.csv")
    d = d[d["metrica"] == "coseno"].sort_values("f1")
    dif, fac = d.head(8), d.tail(8)
    sel = pd.concat([dif, fac])
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    y = np.arange(sel.shape[0])[::-1]
    cols = [VINO] * 8 + [ROSA] * 8
    ax.barh(y, 100 * sel["f1"], color=cols, height=.72)
    ax.set_yticks(y, [f"{t}  (n = {int(n)})" for t, n in zip(sel["tipo"], sel["n"])], fontsize=17)
    for yi, v in zip(y, sel["f1"]):
        ax.text(100 * v + 1, yi, coma(100 * v, 0) + " %", va="center", fontsize=17)
    ax.set_xlim(0, 110)
    ax.set_xlabel("F1 al buscar vecinos de su mismo tipo en su mejor radio (%)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=VINO, label="8 más difíciles"), Patch(color=ROSA, label="8 más fáciles")],
              frameon=False, loc="upper right", fontsize=21)
    guardar(fig, "cub_dificultad_tipos.png")
    return sel


# --------------------------------------------------------------------------- páginas 7–12 (cubetas)


def fig_cubetas() -> None:
    c = json.loads((AN / "cubetas.json").read_text(encoding="utf-8"))
    a = np.load(AN / "cubetas_arrays.npz")
    det = c["detalle"]
    # 7. firmas por tipo
    bits, tipos = a["firmas_bits"], a["firmas_tipos"]
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    ax.imshow(bits, aspect="auto", cmap="gray_r", interpolation="nearest")
    for t in range(1, bits.shape[0] // 5):
        ax.axhline(t * 5 - .5, color=ROSA, lw=3)
    centros = [i * 5 + 2 for i in range(bits.shape[0] // 5)]
    ax.set_yticks(centros, [tipos[i * 5] for i in range(bits.shape[0] // 5)])
    for t in range(1, 16):
        ax.axvline(t * 6 - .5, color="#ffffff", lw=1.2)
    ax.set_xticks([2.5 + 6 * t for t in range(16)], [str(t + 1) for t in range(16)], fontsize=16)
    ax.set_xlabel("tabla (cada una usa 6 bits: negro = 1, blanco = 0)")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    guardar(fig, "cub_firmas.png")

    # 8. reparto de las cubetas de una tabla
    d16 = det["16x6"]
    tam = np.array(d16["tabla0_tamanos_ordenados"])
    esperado = c["n_base"] / 2 ** 6
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    ax.bar(np.arange(tam.size), tam, color=ROSA, width=.8)
    ax.axhline(esperado, color=NEGRO, lw=3, ls="--")
    ax.text(tam.size - 1, esperado + 12, f"reparto parejo: {coma(esperado, 0)}", ha="right", fontsize=21)
    ax.set_xlabel("cubetas de una tabla, de mayor a menor")
    ax.set_ylabel("pacientes en la cubeta")
    ax.set_xticks([])
    ax.set_xlim(-1.5, tam.size + .5)
    guardar(fig, "cub_reparto.png")

    # 9. colisión: probabilidad de ser candidato según el ángulo
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    for cfg, col in (("16x6", ROSA), ("32x6", VINO)):
        e = det[cfg]["curva_empirica"]
        x = np.array(e["centros"])
        p = np.divide(e["candidatos"], e["pares"], out=np.full(len(x), np.nan), where=np.array(e["pares"]) > 0)
        t = det[cfg]["curva_teorica"]
        ax.plot(t["angulos"], 100 * np.array(t["prob"]), color=col, lw=4, label=f"{cfg.replace('x', ' × ')} (teoría)")
        ax.plot(x, 100 * p, "o", color=col, ms=10, label=f"{cfg.replace('x', ' × ')} (medido)")
    av = c["angulo_vecinos"]
    ax.axvspan(av["p25"], av["p75"], color=GRIS, alpha=.35)
    ax.text(av["mediana"], 4, "vecinos\nreales", ha="center", fontsize=20)
    ax.axvline(av["mediana_base"], color=NEGRO, lw=2.5, ls="--")
    ax.text(av["mediana_base"] - 1.5, 6, "paciente\ntípico", fontsize=20, ha="right")
    ax.set_xlim(20, 120)
    ax.set_ylim(0, 102)
    ax.set_xlabel("ángulo entre el paciente consultado y otro (°)")
    ax.set_ylabel("% que comparte alguna cubeta")
    ax.legend(frameon=False, loc="upper right", fontsize=18, ncol=1)
    guardar(fig, "cub_colision.png")

    # 10. candidatos vs vecinos reales recuperados
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    g = c["rejilla"]
    for r_, col in zip((4, 5, 6, 7, 8), ("#e8a0bd", "#e06b99", ROSA, VINO, "#3d0a1d")):
        pts = sorted([(x["frac_candidatos"], x["cobertura_vecinos"], x["L"]) for x in g if x["r"] == r_])
        if pts:
            ax.plot([100 * p[0] for p in pts], [100 * p[1] for p in pts], "-o", color=col, lw=3, ms=9, label=f"r = {r_} bits")
    for cfg in ("16x6", "32x6"):
        x = det[cfg]
        px, py = 100 * x["frac_candidatos"], 100 * x["cobertura_candidatos"]
        ax.plot(px, py, "o", ms=26, mfc="none", mec=NEGRO, mew=3)
        ax.annotate(cfg.replace("x", " × "), (px, py), textcoords="offset points", xytext=(22, -48), fontsize=21,
                    fontweight="bold", arrowprops=dict(arrowstyle="-", color=NEGRO, lw=2))
    ax.set_xlabel("% de la base que se devuelve como candidata")
    ax.set_ylabel("% de los 10 vecinos reales dentro")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 102)
    ax.legend(frameon=False, loc="lower right", fontsize=18)
    guardar(fig, "cub_candidatos_cobertura.png")

    # 11. recall con orden comprimido vs orden original
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    cfgs = ["16x6", "32x6", "16x4"]
    x = np.arange(len(cfgs))
    w = .36
    for k_, (clave, col, nom) in enumerate((("recall_orden_comprimido", GRIS, "ordenar con la firma comprimida"),
                                            ("recall_orden_original", ROSA, "ordenar con el perfil original"))):
        v = [100 * det[cf][clave] for cf in cfgs]
        b = ax.bar(x + (k_ - .5) * w, v, w, color=col, label=nom)
        for r_, vv in zip(b, v):
            ax.text(r_.get_x() + r_.get_width() / 2, vv + 1.5, coma(vv, 0), ha="center", fontsize=21, fontweight="bold")
    ax.set_xticks(x, [f"{cf.replace('x', ' × ')}\n({coma(100 * det[cf]['frac_candidatos'], 0)} % de la base)" for cf in cfgs])
    ax.set_ylim(0, 112)
    ax.set_ylabel("% de los 10 vecinos recuperados")
    ax.legend(frameon=False, loc="upper left", fontsize=19)
    guardar(fig, "cub_reranking.png")


def fig_e2lsh() -> None:
    d = pd.read_csv(AN / "ref_diagnostico_rerank_val.csv")
    d = d[d["n"] == 6459]
    sel = [("LSH 16 × 6", d[(d["method"] == "lsh") & (d["L"] == 16) & (d["r"] == 6)]),
           ("E2LSH p = 2\n32 × 4", d[(d["method"] == "e2lsh_p2") & (d["L"] == 32) & (d["r"] == 4)]),
           ("E2LSH p = 1\n16 × 2", d[(d["method"] == "e2lsh_p1") & (d["L"] == 16) & (d["r"] == 2) & (d["w_factor"] == 0.75)])]
    fig, ax = plt.subplots(figsize=(13.33, 6.2))
    x = np.arange(3)
    w = .36
    for k_, (clave, col, nom) in enumerate((("recall_rerank_proyectado", GRIS, "orden con la firma comprimida"),
                                            ("recall_rerank_exacto_mismos_candidatos", ROSA, "orden con el perfil original"))):
        v = [100 * s[clave].iloc[0] for _, s in sel]
        b = ax.bar(x + (k_ - .5) * w, v, w, color=col, label=nom)
        for r_, vv in zip(b, v):
            ax.text(r_.get_x() + r_.get_width() / 2, vv + 1.5, coma(vv, 0), ha="center", fontsize=21, fontweight="bold")
    ax.set_xticks(x, [f"{n}\n({coma(100 * s['fraction_candidates'].iloc[0], 0)} % de la base)" for n, s in sel])
    ax.set_ylim(0, 112)
    ax.set_ylabel("% de los 10 vecinos recuperados")
    ax.legend(frameon=False, loc="upper left", fontsize=19)
    guardar(fig, "cub_e2lsh.png")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "cubetas":
        fig_cubetas()
        fig_e2lsh()
    else:
        fig_perdida()
        fig_radio()
        print(fig_dificultad()[["tipo", "n", "f1"]].to_string())
