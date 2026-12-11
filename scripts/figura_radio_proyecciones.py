"""Figuras y tablas del radio crudo vs proyecciones (apéndice 017).

    python scripts/figura_radio_proyecciones.py

Lee ``results/analisis/radio_proyecciones.json`` y ``radio_proyecciones_por_tipo.csv`` (salida de
``analisis_radio_proyecciones.py``) y escribe en ``results/figures/``:

* ``proy_radio_curvas.png``: F1 contra radio relativo, crudo vs proyecciones (un panel por distancia, N = 50);
* ``proy_perdida_m.png``: pérdida de F1 y Jaccard contra m (media ± desviación sobre semillas, un color por N);
* ``proy_por_tipo.png``: F1 por tipo de cáncer, crudo y pérdida de la proyección con m = 256;
y la tabla ``results/analisis/radio_proyecciones_resumen.csv``.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "analisis"
FIG = ROOT / "results" / "figures"
NOMBRES = {"coseno": "Coseno", "euclidiana": "Euclidiana", "manhattan": "Manhattan"}
SKETCH = {"coseno": ["simhash", "rp"], "euclidiana": ["rp"], "manhattan": ["cauchy"]}
ETIQ = {"simhash": "SimHash", "rp": "RP gaussiana", "cauchy": "Cauchy (mediana)"}
COL_N = {20: "#1b9e77", 50: "#d95f02", 200: "#7570b3"}


def cargar() -> tuple[pd.DataFrame, list[dict], pd.DataFrame]:
    d = json.loads((OUT / "radio_proyecciones.json").read_text(encoding="utf-8"))
    filas = []
    for p in d["partes"]:
        for e in p["espacios"]:
            filas.append({"metrica": p["metrica"], "N": p["N"], "semilla": p["semilla"], "espacio": e["espacio"],
                          "m": e["m"] if e["m"] is not None else 0, "rel_mejor": e["rel_mejor"], "prec": e["prec"],
                          "cob": e["cob"], "f1": e["f1"], "f1_en_rel_crudo": e["f1_en_rel_crudo"],
                          "jaccard": e["jaccard"], "sin_vecinos": e["sin_vecinos"], "n_tipos": p["n_tipos"]})
    pt = pd.read_csv(OUT / "radio_proyecciones_por_tipo.csv", keep_default_na=False)
    pt["m"] = pd.to_numeric(pt["m"], errors="coerce")   # el crudo no tiene m (celda vacía)
    return pd.DataFrame(filas), d["partes"], pt


def resumen(df: pd.DataFrame) -> pd.DataFrame:
    crudo = df[df["espacio"] == "crudo"].set_index(["metrica", "N", "semilla"])
    filas = []
    for (mt, N, s, esp, m), g in df[df["espacio"] != "crudo"].groupby(["metrica", "N", "semilla", "espacio", "m"]):
        c = crudo.loc[(mt, N, s)]
        filas.append({"metrica": mt, "N": N, "semilla": s, "espacio": esp, "m": m,
                      "dF1": c["f1"] - g["f1"].iloc[0], "dprec": c["prec"] - g["prec"].iloc[0],
                      "dcob": c["cob"] - g["cob"].iloc[0], "jaccard": g["jaccard"].iloc[0],
                      "f1_crudo": c["f1"], "f1_proy": g["f1"].iloc[0]})
    r = pd.DataFrame(filas)
    out = (r.groupby(["metrica", "espacio", "N", "m"])
           .agg(f1_crudo=("f1_crudo", "mean"), f1_proy=("f1_proy", "mean"), dF1=("dF1", "mean"), dF1_sd=("dF1", "std"),
                dprec=("dprec", "mean"), dcob=("dcob", "mean"), jaccard=("jaccard", "mean"),
                jaccard_sd=("jaccard", "std"), semillas=("semilla", "nunique")).reset_index())
    out.to_csv(OUT / "radio_proyecciones_resumen.csv", index=False)
    return out


UNIDAD = {"coseno": "grados (ángulo entre perfiles)", "euclidiana": "unidades de z-score (distancia L2)",
          "manhattan": "unidades de z-score (distancia L1)"}


def fig_curvas(partes: list[dict]) -> None:
    """F1 contra el radio en las unidades reales de cada distancia (abajo) y relativo a la mediana (arriba)."""
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.2))
    for ax, mt in zip(axs, NOMBRES):
        ps = [p for p in partes if p["metrica"] == mt and p["N"] == 50]
        if not ps:
            continue
        rel = np.array(ps[0]["rel"])
        esc = 180 / np.pi if mt == "coseno" else 1.0          # coseno: radianes -> grados
        curvas, meds = defaultdict(list), defaultdict(list)
        for p in ps:
            for e in p["espacios"]:
                curvas[(e["espacio"], e["m"])].append(e["f1_curva"])
                meds[(e["espacio"], e["m"])].append(e["mediana"])
        med_raw = float(np.mean(meds[("crudo", None)])) * esc
        ymax = 0.0
        for (esp, m), lst in curvas.items():
            y = np.mean(lst, axis=0)
            x = rel * float(np.mean(meds[(esp, m)])) * esc   # cada espacio con su propia mediana (misma unidad)
            ymax = max(ymax, float(y.max()))
            if esp == "crudo":
                ax.plot(x, y, "k-", lw=3, label="crudo (20.311 genes)")
            elif m in (64, 1024):
                ax.plot(x, y, "--" if m == 64 else "-", lw=1.8, label=f"{ETIQ[esp]} m={m}")
        ax.set_xlim(rel[0] * med_raw, rel[-1] * med_raw)
        ax.set_ylim(0, ymax * 1.08)
        ax.set_title(NOMBRES[mt])
        ax.set_xlabel(f"Radio de búsqueda: {UNIDAD[mt]}")
        sec = ax.secondary_xaxis("top", functions=(lambda x, mr=med_raw: x / mr, lambda r, mr=med_raw: r * mr))
        sec.set_xlabel("radio / distancia mediana del crudo", fontsize=8)
        ax.grid(alpha=.3)
        ax.legend(fontsize=8, loc="upper left")
    axs[0].set_ylabel("F1 (media de semillas)")
    fig.suptitle("Curva de F1 contra el radio: datos crudos vs proyecciones (N = 50), cada distancia en su escala")
    fig.tight_layout()
    fig.savefig(FIG / "proy_radio_curvas.png", dpi=130)
    plt.close(fig)


def fig_perdida(res: pd.DataFrame) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for j, mt in enumerate(NOMBRES):
        for esp in SKETCH[mt]:
            for N, col in COL_N.items():
                g = res[(res["metrica"] == mt) & (res["espacio"] == esp) & (res["N"] == N)].sort_values("m")
                if g.empty:
                    continue
                ls = "-" if esp != "rp" or mt == "euclidiana" else "--"
                axs[0, j].errorbar(g["m"], 100 * g["dF1"], 100 * g["dF1_sd"].fillna(0), color=col, ls=ls, marker="o",
                                   capsize=3, label=f"{ETIQ[esp]} N={N}")
                axs[1, j].errorbar(g["m"], g["jaccard"], g["jaccard_sd"].fillna(0), color=col, ls=ls, marker="o",
                                   capsize=3)
        axs[0, j].set_title(NOMBRES[mt])
        axs[0, j].axhline(0, color="gray", lw=.8)
        axs[1, j].set_xscale("log", base=2)
        axs[1, j].set_xticks([64, 256, 1024], ["64", "256", "1.024"])
        axs[1, j].set_xlabel("m (dimensiones o bits de la proyección)")
        axs[0, j].legend(fontsize=7)
        for a in axs[:, j]:
            a.grid(alpha=.3)
    axs[0, 0].set_ylabel("Pérdida de F1 (puntos, crudo − proyección)")
    axs[1, 0].set_ylabel("Jaccard de vecindarios (crudo vs proyección)")
    fig.suptitle("Cuánto se pierde al buscar en la proyección (media ± desv. entre semillas)")
    fig.tight_layout()
    fig.savefig(FIG / "proy_perdida_m.png", dpi=130)
    plt.close(fig)


def fig_por_tipo(pt: pd.DataFrame, m_ref: int = 256, N_ref: int = 50) -> pd.DataFrame | None:
    g = pt[(pt["N"] == N_ref) & ((pt["espacio"] == "crudo") | (pt["m"] == m_ref))]
    if g.empty:
        return None
    # F1 por tipo: media ponderada por consultas sobre las semillas
    g = g.assign(w=g["n_consultas"], f1w=g["f1"] * g["n_consultas"])
    agg = (g.groupby(["metrica", "espacio", "tipo"]).agg(w=("w", "sum"), f1w=("f1w", "sum")).reset_index())
    agg["f1"] = agg["f1w"] / agg["w"].where(agg["w"] > 0)
    fig, axs = plt.subplots(2, 3, figsize=(16, 13))
    tablas = []
    for j, mt in enumerate(NOMBRES):
        crudo = agg[(agg["metrica"] == mt) & (agg["espacio"] == "crudo")].set_index("tipo")
        tipos = crudo.sort_values("f1").index.tolist()
        ax = axs[0, j]
        ax.barh(tipos, crudo.loc[tipos, "f1"], color="#999999", label="crudo")
        perd = {}
        for esp in SKETCH[mt]:
            sk = agg[(agg["metrica"] == mt) & (agg["espacio"] == esp)].set_index("tipo")
            ax.scatter(sk.reindex(tipos)["f1"], tipos, s=28, label=f"{ETIQ[esp]} m={m_ref}", zorder=3)
            t = crudo[["f1", "w"]].join(sk[["f1"]], rsuffix="_proy")
            t["dF1"] = t["f1"] - t["f1_proy"]
            t["metrica"], t["espacio"] = mt, esp
            tablas.append(t.reset_index())
            perd[esp] = t["dF1"]
        top = max([float(crudo["f1"].max())] + [float(agg[(agg["metrica"] == mt) & (agg["espacio"] == e)]["f1"].max())
                                                for e in SKETCH[mt]])
        ax.set_xlim(0, top * 1.05)
        ax.set_title(f"{NOMBRES[mt]}: F1 por tipo")
        ax.set_xlabel("F1 (en el radio óptimo del crudo)")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="x", alpha=.3)
        ax2 = axs[1, j]
        orden = perd[SKETCH[mt][0]].sort_values().index.tolist()
        for k, esp in enumerate(SKETCH[mt]):
            ax2.barh(np.arange(len(orden)) + 0.38 * (k - (len(SKETCH[mt]) - 1) / 2), perd[esp].reindex(orden),
                     height=0.36, label=f"{ETIQ[esp]} m={m_ref}")
        ax2.set_yticks(np.arange(len(orden)), orden)
        lim = max(float(abs(v).max()) for v in perd.values()) * 1.1
        ax2.set_xlim(-lim, lim)
        ax2.axvline(0, color="gray", lw=.8)
        ax2.set_title(f"{NOMBRES[mt]}: pérdida de F1 (crudo − proyección)")
        ax2.set_xlabel("puntos de F1 (escala propia de cada panel)")
        ax2.legend(fontsize=8, loc="lower right")
        ax2.grid(axis="x", alpha=.3)
    fig.suptitle(f"Por tipo de cáncer, muestreo semialeatorio (N={N_ref}, m={m_ref}); los tipos chicos tienen pocas consultas")
    fig.subplots_adjust(left=0.05, right=0.99, top=0.96, bottom=0.04, wspace=0.18, hspace=0.12)
    fig.savefig(FIG / "proy_por_tipo.png", dpi=130)
    plt.close(fig)
    tab = pd.concat(tablas).rename(columns={"w": "consultas", "f1": "f1_crudo", "f1_proy": "f1_proy"})
    tab.to_csv(OUT / "radio_proyecciones_por_tipo_resumen.csv", index=False)
    return tab


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    df, partes, pt = cargar()
    res = resumen(df)
    fig_curvas(partes)
    fig_perdida(res)
    tab = fig_por_tipo(pt)
    print(res[res["N"] == 50].to_string(index=False))
    if tab is not None:
        print(tab.sort_values("dF1", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
