"""Tablas y figuras del apéndice 018: estimadores vs teoría (A), media geométrica vs mediana (B), protocolos de
muestreo (C), leave-one-out con todos los pacientes y análisis de causas.

    python scripts/figura_radio_extras.py

Lee ``results/analisis/radio_extras/``, ``radio_completo/``, ``radio_proyecciones.json`` y ``radio_medidas.json``
y escribe en ``results/figures/ext_*.png`` y ``results/analisis/ext_*.csv``. Cada panel usa la escala propia de
su magnitud (no todo entre 0 y 1).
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
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
AN = ROOT / "results" / "analisis"
FIG = ROOT / "results" / "figures"
NOMBRES = {"coseno": "Coseno", "euclidiana": "Euclidiana", "manhattan": "Manhattan"}
M_LISTA = [64, 256, 1024]


def leer(patron: str, carpeta: Path) -> list[dict]:
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(carpeta.glob(patron))]


def filas_espacios(partes: list[dict], protocolo: str) -> pd.DataFrame:
    filas = []
    for p in partes:
        crudo = next(e for e in p["espacios"] if e["espacio"] == "crudo")
        for e in p["espacios"]:
            if e["espacio"] == "cauchy":        # el apéndice 017 llamaba "cauchy" a la versión con mediana
                e = {**e, "espacio": "cauchy_mediana"}
            filas.append({"protocolo": protocolo, "metrica": p["metrica"], "semilla": p["semilla"], "espacio": e["espacio"],
                          "m": e["m"] or 0, "prec": e["prec"], "cob": e["cob"], "f1": e["f1"], "jaccard": e["jaccard"],
                          "dF1": crudo["f1"] - e["f1"], "f1_crudo": crudo["f1"], "prec_crudo": crudo["prec"],
                          "cob_crudo": crudo["cob"], "rel_mejor": e["rel_mejor"]})
    return pd.DataFrame(filas)


# ----------------------------------------------------------------------------------------------- A
def exp_a() -> pd.DataFrame:
    filas = [f for a in leer("A_s*.json", AN / "radio_extras") for f in a]
    df = pd.DataFrame(filas)
    t = (df.groupby(["metrica", "sketch", "m"]).agg(sesgo_rel=("sesgo_rel", "mean"), desv_rel=("desv_rel", "mean"),
                                                    rmse_rel=("rmse_rel", "mean"), rmse_sd=("rmse_rel", "std"),
                                                    teoria=("desv_rel_teoria", "mean"), semillas=("semilla", "nunique"))
         .reset_index())
    t["rmse_sobre_teoria"] = t["rmse_rel"] / t["teoria"]
    t.to_csv(AN / "ext_A_estimadores.csv", index=False)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.8))
    etq = {"simhash": "SimHash", "rp": "RP gaussiana", "cauchy_mediana": "Cauchy: mediana", "cauchy_gm": "Cauchy: media geométrica"}
    for ax, mt in zip(axs, NOMBRES):
        for k, (sk, g) in enumerate(t[t["metrica"] == mt].groupby("sketch")):
            g = g.sort_values("m")
            c = f"C{k}"
            ax.errorbar(g["m"], g["rmse_rel"], g["rmse_sd"].fillna(0), marker="o", color=c, capsize=3, label=f"{etq[sk]} (medido)")
            ax.plot(g["m"], g["teoria"], "--", color=c, lw=1.3, label=f"{etq[sk]} (teoría)" if k < 2 else None)
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_xticks(M_LISTA, ["64", "256", "1.024"])
        ax.set_title(NOMBRES[mt])
        ax.set_xlabel("m (dimensiones o bits)")
        ax.grid(alpha=.3, which="both")
        ax.legend(fontsize=7)
    axs[0].set_ylabel("error relativo de la distancia estimada (RMS)")
    fig.suptitle("Experimento A: error de cada estimador de distancia, medido (puntos, 3 semillas) vs teoría (líneas)")
    fig.tight_layout()
    fig.savefig(FIG / "ext_A_estimadores.png", dpi=130)
    plt.close(fig)
    return t


# ----------------------------------------------------------------------------------------------- protocolos
def cargar_protocolos() -> pd.DataFrame:
    d17 = json.loads((AN / "radio_proyecciones.json").read_text(encoding="utf-8"))
    p17 = [p for p in d17["partes"] if p["N"] == 50]
    partes = {"semialeatorio 1.000 (017)": p17,
              "estratificado ~907 (C)": leer("C_*_s*.json", AN / "radio_extras"),
              "leave-one-out 9.227": leer("LOO_*_s*.json", AN / "radio_completo")}
    df = pd.concat([filas_espacios(p, k) for k, p in partes.items()], ignore_index=True)
    return df


def tabla_protocolos(df: pd.DataFrame) -> pd.DataFrame:
    med = json.loads((AN / "radio_medidas.json").read_text(encoding="utf-8"))
    filas = []
    for mt in NOMBRES:
        m0 = med[mt]
        i = int(np.argmax(m0["f1"]))
        filas.append({"protocolo": "diapositiva 7: 150 estratificadas", "metrica": mt, "f1_crudo": m0["f1"][i],
                      "prec_crudo": m0["precision"][i], "cob_crudo": m0["cobertura"][i], "semillas": 1,
                      "f1_sd": np.nan})
    crudo = df[df["espacio"] == "crudo"]
    for (pr, mt), g in crudo.groupby(["protocolo", "metrica"]):
        filas.append({"protocolo": pr, "metrica": mt, "f1_crudo": g["f1"].mean(), "prec_crudo": g["prec"].mean(),
                      "cob_crudo": g["cob"].mean(), "semillas": g["semilla"].nunique(), "f1_sd": g["f1"].std()})
    t = pd.DataFrame(filas)
    t.to_csv(AN / "ext_C_protocolos_crudo.csv", index=False)
    return t


def fig_protocolos(t: pd.DataFrame, df: pd.DataFrame) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    orden = ["diapositiva 7: 150 estratificadas", "semialeatorio 1.000 (017)", "estratificado ~907 (C)", "leave-one-out 9.227"]
    abre = ["diap. 7\n150 estrat.", "semialeat.\n1.000", "estrat.\n~907", "leave-one-out\n9.227"]
    for j, mt in enumerate(NOMBRES):
        g = t[t["metrica"] == mt].set_index("protocolo").reindex(orden)
        ax = axs[0, j]
        ax.bar(abre, g["f1_crudo"], yerr=g["f1_sd"].fillna(0), color=["#999999", "#d95f02", "#1b9e77", "#7570b3"], capsize=4)
        ax.set_ylim(g["f1_crudo"].min() * 0.85, g["f1_crudo"].max() * 1.06)
        ax.set_title(f"{NOMBRES[mt]}: F1 en el radio óptimo (crudo)")
        for k, v in enumerate(g["f1_crudo"]):
            ax.text(k, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9)
        ax.grid(axis="y", alpha=.3)
        ax2 = axs[1, j]
        sk = {"coseno": ["simhash", "rp"], "euclidiana": ["rp"], "manhattan": ["cauchy_mediana", "cauchy_gm"]}[mt]
        for k, pr in enumerate(orden[1:]):
            for sx, esp in enumerate([e for e in sk if e in set(df["espacio"])]):
                s = df[(df["protocolo"] == pr) & (df["metrica"] == mt) & (df["espacio"] == esp) & (df["m"] == 256)]
                if s.empty:
                    continue
                ax2.bar(sx + 0.27 * (k - 1), s["dF1"].mean() * 100, width=0.25, yerr=s["dF1"].std() * 100 if len(s) > 1 else 0,
                        color=["#d95f02", "#1b9e77", "#7570b3"][k], capsize=3,
                        label=pr if sx == 0 else None)
        ax2.set_xticks(range(len([e for e in sk if e in set(df["espacio"])])),
                       [e for e in sk if e in set(df["espacio"])])
        ax2.set_title(f"{NOMBRES[mt]}: pérdida de F1 con m = 256")
        ax2.set_ylabel("puntos de F1")
        ax2.grid(axis="y", alpha=.3)
        ax2.legend(fontsize=7)
    fig.suptitle("Experimento C: el mismo resultado bajo cuatro protocolos de consultas")
    fig.tight_layout()
    fig.savefig(FIG / "ext_C_protocolos.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- B
def exp_b(df: pd.DataFrame) -> pd.DataFrame:
    b = filas_espacios(leer("B_manhattan_s*.json", AN / "radio_extras"), "semialeatorio 1.000 (B)")
    todo = pd.concat([b, df[df["metrica"] == "manhattan"]], ignore_index=True)
    todo = todo[todo["espacio"].isin(["cauchy_mediana", "cauchy_gm"])]
    t = (todo.groupby(["protocolo", "espacio", "m"]).agg(dF1=("dF1", "mean"), dF1_sd=("dF1", "std"), f1=("f1", "mean"),
                                                         jaccard=("jaccard", "mean"), semillas=("semilla", "nunique"))
         .reset_index())
    t.to_csv(AN / "ext_B_gm_vs_mediana.csv", index=False)
    prot = ["semialeatorio 1.000 (B)", "estratificado ~907 (C)", "leave-one-out 9.227"]
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
    for ax, pr in zip(axs, prot):
        g = t[t["protocolo"] == pr]
        for k, esp in enumerate(["cauchy_mediana", "cauchy_gm"]):
            h = g[g["espacio"] == esp].sort_values("m")
            ax.bar(np.arange(len(h)) + 0.2 * (2 * k - 1), 100 * h["dF1"], width=0.38, yerr=100 * h["dF1_sd"].fillna(0),
                   capsize=3, label="mediana (Indyk)" if esp == "cauchy_mediana" else "media geométrica (Li et al.)")
        ax.set_xticks(range(3), [f"m={m}" for m in M_LISTA])
        ax.set_title(pr)
        ax.set_ylabel("pérdida de F1 (puntos)")
        ax.grid(axis="y", alpha=.3)
        ax.legend(fontsize=8)
    fig.suptitle("Experimento B: sketch de Cauchy para Manhattan, mediana vs media geométrica")
    fig.tight_layout()
    fig.savefig(FIG / "ext_B_gm_vs_mediana.png", dpi=130)
    plt.close(fig)
    return t


# ----------------------------------------------------------------------------------------------- LOO por tipo
def loo_por_tipo() -> pd.DataFrame:
    filas = []
    for p in leer("LOO_*_s*.json", AN / "radio_completo"):
        for r in p["por_tipo"]:
            filas.append({**r, "metrica": p["metrica"], "semilla": p["semilla"]})
    pt = pd.DataFrame(filas)
    pt["m"] = pt["m"].fillna(0)
    crudo = pt[pt["espacio"] == "crudo"].groupby(["metrica", "tipo"]).agg(f1_crudo=("f1", "mean"), n_consultas=("n_consultas", "first"),
                                                                          prec_crudo=("prec", "mean"), cob_crudo=("cob", "mean")).reset_index()
    sk = pt[(pt["espacio"] != "crudo") & (pt["m"] == 256)].groupby(["metrica", "tipo", "espacio"]).agg(f1_proy=("f1", "mean")).reset_index()
    t = sk.merge(crudo, on=["metrica", "tipo"])
    t["dF1"] = t["f1_crudo"] - t["f1_proy"]
    t.to_csv(AN / "ext_LOO_por_tipo.csv", index=False)
    return t


def fig_loo_por_tipo(t: pd.DataFrame) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(16, 13))
    for j, mt in enumerate(NOMBRES):
        g = t[t["metrica"] == mt]
        crudo = g.drop_duplicates("tipo").set_index("tipo")
        tipos = crudo.sort_values("f1_crudo").index.tolist()
        ax = axs[0, j]
        ax.barh(tipos, crudo.loc[tipos, "f1_crudo"], color="#999999", label="crudo")
        for esp, gg in g.groupby("espacio"):
            gg = gg.set_index("tipo").reindex(tipos)
            ax.scatter(gg["f1_proy"], tipos, s=26, zorder=3, label=f"{esp} m=256")
        ax.set_xlim(0, crudo["f1_crudo"].max() * 1.05)
        ax.set_title(f"{NOMBRES[mt]}: F1 por tipo (todos los pacientes)")
        ax.set_xlabel("F1 en el radio óptimo del crudo")
        ax.legend(fontsize=8, loc="lower right")
        ax.grid(axis="x", alpha=.3)
        ax2 = axs[1, j]
        esps = sorted(g["espacio"].unique())
        base = g[g["espacio"] == esps[0]].set_index("tipo").sort_values("dF1")
        orden = base.index.tolist()
        for k, esp in enumerate(esps):
            gg = g[g["espacio"] == esp].set_index("tipo").reindex(orden)
            ax2.barh(np.arange(len(orden)) + 0.38 * (k - (len(esps) - 1) / 2), gg["dF1"], height=0.36, label=f"{esp} m=256")
        ax2.set_yticks(np.arange(len(orden)), [f"{o} (n={int(crudo.loc[o, 'n_consultas'])})" for o in orden], fontsize=8)
        lim = g["dF1"].abs().max() * 1.1
        ax2.set_xlim(-lim, lim)
        ax2.axvline(0, color="gray", lw=.8)
        ax2.set_title(f"{NOMBRES[mt]}: pérdida de F1 por tipo")
        ax2.set_xlabel("puntos de F1 (escala propia)")
        ax2.legend(fontsize=8, loc="lower right")
        ax2.grid(axis="x", alpha=.3)
    fig.suptitle("Leave-one-out con los 9.227 pacientes: F1 y pérdida por tipo de cáncer (n = pacientes del tipo)")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.96, bottom=0.04, wspace=0.28, hspace=0.12)
    fig.savefig(FIG / "ext_LOO_por_tipo.png", dpi=130)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------- causas
def causas(t_loo: pd.DataFrame) -> dict:
    res = {}
    fig, axs = plt.subplots(1, 3, figsize=(18, 6.4))
    fig2, axs2 = plt.subplots(2, 3, figsize=(16, 9))
    pares = []
    for j, mt in enumerate(NOMBRES):
        c = json.loads((AN / "radio_completo" / f"LOO_causas_{mt}.json").read_text(encoding="utf-8"))
        tipos = c["tipos"]
        conf = np.array(c["confusion"])
        fr = conf / np.maximum(conf.sum(1, keepdims=True), 1)
        off = fr.copy()
        np.fill_diagonal(off, np.nan)
        # tipos ordenados por tamaño para leer la matriz
        tab = pd.DataFrame(c["por_tipo"]).set_index("tipo")
        orden = tab.sort_values("n", ascending=False).index.tolist()
        ix = [tipos.index(o) for o in orden]
        im = axs[j].imshow(off[np.ix_(ix, ix)], cmap="magma_r", vmin=0, vmax=np.nanpercentile(off, 99))
        axs[j].set_xticks(range(len(orden)), orden, rotation=90, fontsize=6)
        axs[j].set_yticks(range(len(orden)), orden, fontsize=6)
        axs[j].set_title(f"{NOMBRES[mt]}: fracción de vecinos de otro tipo")
        axs[j].set_xlabel("tipo del vecino")
        axs[j].set_ylabel("tipo de la consulta")
        fig.colorbar(im, ax=axs[j], fraction=0.046)
        for a in range(len(tipos)):
            for b in range(len(tipos)):
                if a != b:
                    pares.append({"metrica": mt, "consulta": tipos[a], "vecino": tipos[b], "fraccion_vecinos": fr[a, b]})
        # F1 por tipo vs contraste intra/inter y vs tamaño
        f1 = t_loo[t_loo["metrica"] == mt].drop_duplicates("tipo").set_index("tipo")["f1_crudo"]
        tab["f1"] = f1.reindex(tab.index)
        r_c = spearmanr(tab["contraste"], tab["f1"])
        r_n = spearmanr(np.log(tab["n"]), tab["f1"])
        r_h = spearmanr(tab["nk_medio"], tab["f1"])
        res[mt] = {"spearman_contraste": [r_c.statistic, r_c.pvalue], "spearman_logn": [r_n.statistic, r_n.pvalue],
                   "spearman_nk": [r_h.statistic, r_h.pvalue], "hubness": c["hubness"], "radio_abs": c["radio_abs"]}
        for ax, col, etq in ((axs2[0, j], "contraste", "contraste = mediana(distancia a otros tipos) / mediana(distancia al propio tipo)"),
                             (axs2[1, j], "n", "pacientes del tipo (escala log)")):
            ax.scatter(tab[col], tab["f1"], s=26)
            for tp, rw in tab.iterrows():
                ax.annotate(tp, (rw[col], rw["f1"]), fontsize=7, xytext=(2, 2), textcoords="offset points")
            if col == "n":
                ax.set_xscale("log")
            ax.set_xlabel(etq, fontsize=8)
            ax.set_ylabel("F1 por tipo (crudo)")
            rr = r_c if col == "contraste" else r_n
            ax.set_title(f"{NOMBRES[mt]}: Spearman = {rr.statistic:+.2f} (p = {rr.pvalue:.3g})")
            ax.grid(alpha=.3)
        res[mt]["tabla"] = tab.reset_index().to_dict("records")
    fig.suptitle("Causas: con qué tipos se confunde cada tipo dentro del radio óptimo (tipos ordenados por tamaño, diagonal omitida)")
    fig.tight_layout()
    fig.savefig(FIG / "ext_causas_confusion.png", dpi=130)
    plt.close(fig)
    fig2.suptitle("Causas: por qué algunos tipos se recuperan mal (F1 en el radio óptimo, todos los pacientes)")
    fig2.tight_layout()
    fig2.savefig(FIG / "ext_causas_scatter.png", dpi=130)
    plt.close(fig2)
    pd.DataFrame(pares).sort_values("fraccion_vecinos", ascending=False).groupby("metrica").head(25).to_csv(
        AN / "ext_causas_pares.csv", index=False)
    pd.concat([pd.DataFrame(res[m]["tabla"]).assign(metrica=m) for m in NOMBRES]).to_csv(AN / "ext_causas_por_tipo.csv", index=False)
    return res


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    A = exp_a()
    print("== A: error medido vs teoría (media de 3 semillas)")
    print(A[["metrica", "sketch", "m", "sesgo_rel", "rmse_rel", "teoria", "rmse_sobre_teoria"]].round(4).to_string(index=False))
    df = cargar_protocolos()
    t = tabla_protocolos(df)
    fig_protocolos(t, df)
    print("\n== Protocolos (F1 del crudo en su radio óptimo)")
    print(t.round(4).to_string(index=False))
    B = exp_b(df)
    print("\n== B: pérdida de F1 (puntos), mediana vs media geométrica")
    print(B.assign(dF1=100 * B["dF1"], dF1_sd=100 * B["dF1_sd"]).round(2).to_string(index=False))
    # resumen de pérdida por protocolo, distancia y m (para el apéndice)
    s = (df[df["espacio"] != "crudo"].groupby(["protocolo", "metrica", "espacio", "m"])
         .agg(dF1=("dF1", "mean"), dF1_sd=("dF1", "std"), jaccard=("jaccard", "mean"), semillas=("semilla", "nunique")).reset_index())
    s.to_csv(AN / "ext_perdida_por_protocolo.csv", index=False)
    tl = loo_por_tipo()
    fig_loo_por_tipo(tl)
    res = causas(tl)
    print("\n== Causas")
    for mt, r in res.items():
        print(mt, "radio abs", round(r["radio_abs"], 3), "| Spearman F1~contraste", np.round(r["spearman_contraste"], 3),
              "| F1~log n", np.round(r["spearman_logn"], 3), "| F1~N10", np.round(r["spearman_nk"], 3),
              "| hubness asim", round(r["hubness"]["asimetria"], 2), "max", r["hubness"]["max"],
              "nunca vecino", round(r["hubness"]["frac_nunca_vecino"], 3), r["hubness"]["top30_tipos"])
    print("\n== Pares más confundidos (coseno)")
    pr = pd.read_csv(AN / "ext_causas_pares.csv")
    print(pr[pr["metrica"] == "coseno"].head(12).round(3).to_string(index=False))
    print("\n== LOO: mayores pérdidas por tipo (m=256)")
    print(tl.sort_values("dF1", ascending=False).head(10)[["metrica", "tipo", "espacio", "n_consultas", "f1_crudo", "f1_proy", "dF1"]].round(3).to_string(index=False))
    json.dump({m: {k: v for k, v in r.items() if k != "tabla"} for m, r in res.items()},
              open(AN / "ext_causas_resumen.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
