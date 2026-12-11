"""Radio de búsqueda: datos crudos vs proyecciones, por tipo de cáncer, con regiones semialeatorias (apéndice 017).

    python scripts/analisis_radio_proyecciones.py                      # corrida completa
    python scripts/analisis_radio_proyecciones.py --n-regiones 100 --semillas 0 --N 50 --m 1024   # prueba corta

Para cada distancia (coseno, euclidiana, Manhattan), N (nodos por región) y semilla:

1. Se eligen ``n_regiones`` consultas con regiones semialeatorias EN EL ESPACIO CRUDO (20.311 genes, log2 +
   z-score): centro = punto intermedio entre dos pacientes al azar; región = los N nodos más cercanos al
   centro; consulta = un nodo al azar de la región (``tcgaknn.radio.muestrear_regiones``).
2. Con esas mismas consultas se mide la curva de radio (precisión, cobertura, F1; radio relativo = radio /
   distancia mediana) sobre los datos crudos y sobre las proyecciones de cada distancia:

   * coseno: SimHash (ángulo = pi · Hamming / b) y proyección gaussiana (ángulo entre proyecciones normalizadas);
   * euclidiana: proyección gaussiana / sqrt(m);
   * Manhattan: proyección de Cauchy, con la mediana de |Δy| como estimador de L1 (Indyk).

   Todas son prefijos (m = 64, 256, 1.024) de una misma matriz por semilla.
3. Se guarda por (distancia, N, semilla) un JSON en ``results/analisis/radio_proyecciones/`` (la corrida es
   reanudable) y al final se agregan en ``results/analisis/radio_proyecciones.json`` y
   ``results/analisis/radio_proyecciones_por_tipo.csv``.

La matriz L1 exacta 9.227 x 9.227 se calcula una vez con ``cdist`` y se guarda en ``data/analisis/dist_l1.npy``.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tcgaknn import analisis as an  # noqa: E402
from tcgaknn import radio  # noqa: E402
from tcgaknn.algoritmos.lp.e2lsh import E2LSH  # noqa: E402

METRICAS = ("coseno", "euclidiana", "manhattan")
OUT = ROOT / "results" / "analisis"
PARTES = OUT / "radio_proyecciones"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ------------------------------------------------------------------ distancias exactas
def l1_matriz(Zd: np.ndarray, ruta: Path, pool: ThreadPoolExecutor) -> np.ndarray:
    """Matriz L1 exacta n x n (float32, memmap). Se calcula una sola vez."""
    n = Zd.shape[0]
    if ruta.exists():
        M = np.load(ruta, mmap_mode="r")
        if M.shape == (n, n):
            return M
    log(f"calculando matriz L1 {n}x{n} (una vez, ~10 min)")
    tmp = ruta.with_suffix(".tmp.npy")
    M = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(n, n))

    def bloque(a: int) -> None:
        M[a:a + 16] = cdist(Zd[a:a + 16], Zd, metric="cityblock")

    list(pool.map(bloque, range(0, n, 16)))
    M.flush()
    del M
    tmp.replace(ruta)
    return np.load(ruta, mmap_mode="r")


def l1_a_todos(c: np.ndarray, Zd: np.ndarray, pool: ThreadPoolExecutor, bloque: int = 1024) -> np.ndarray:
    n = Zd.shape[0]
    out = np.empty(n, dtype=np.float64)

    def f(a: int) -> None:
        out[a:a + bloque] = cdist(c[None, :], Zd[a:a + bloque], metric="cityblock")[0]

    list(pool.map(f, range(0, n, bloque)))
    return out


def d_euclid(V: np.ndarray, nv: np.ndarray, q: np.ndarray, base: np.ndarray) -> np.ndarray:
    sq = nv[q][:, None] + nv[base][None, :] - 2.0 * (V[q] @ V[base].T)
    return np.sqrt(np.maximum(sq, 0.0)).astype(np.float32)


def d_angulo(V: np.ndarray, q: np.ndarray, base: np.ndarray) -> np.ndarray:
    """Ángulo entre filas ya normalizadas."""
    return np.arccos(np.clip(V[q] @ V[base].T, -1.0, 1.0)).astype(np.float32)


def normaliza(V: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(V, axis=1, keepdims=True)
    return (V / np.where(n > 0, n, 1.0)).astype(np.float32)


def d_cauchy(Yc: np.ndarray, m: int, q: np.ndarray, base: np.ndarray, pool: ThreadPoolExecutor) -> np.ndarray:
    """L1 estimada = mediana de |Δy| sobre las primeras m proyecciones de Cauchy."""
    Yb = Yc[base, :m]
    out = np.empty((q.size, base.size), dtype=np.float32)

    def f(a: int) -> None:
        for i in range(a, min(a + 16, q.size)):
            out[i] = np.median(np.abs(Yb - Yc[q[i], :m]), axis=1)

    list(pool.map(f, range(0, q.size, 16)))
    return out


# ------------------------------------------------------------------ corrida
def evaluar(metrica, N, semilla, q, radios_region, y, D_raw, proyecciones, rel, base, loo=False):
    """Compara el crudo con cada proyección y arma el registro (JSON + filas por tipo)."""
    yq, yb = y[q], y[base]
    raw = radio.curvas_radio(D_raw, yq, yb, rel, loo=loo)
    ib = radio.mejor_indice(raw["f1"])
    R_raw = rel[ib] * raw["mediana"]
    tipos = [str(t) for t in raw["tipos"]]
    por_tipo, espacios = [], []

    def agrega(nombre, m, c, D):
        ip = radio.mejor_indice(c["f1"])
        esp = {
            "espacio": nombre, "m": m, "mediana": c["mediana"],
            "rel_mejor": float(rel[ip]), "prec": float(c["prec"][ip]), "cob": float(c["cob"][ip]),
            "f1": float(c["f1"][ip]), "sin_vecinos": float(c["sin_vecinos"][ip]),
            "prec_en_rel_crudo": float(c["prec"][ib]), "cob_en_rel_crudo": float(c["cob"][ib]),
            "f1_en_rel_crudo": float(c["f1"][ib]),
            "jaccard": 1.0 if nombre == "crudo" else radio.jaccard_vecindarios(D_raw, D, R_raw, rel[ib] * c["mediana"]),
            "f1_curva": [float(v) for v in c["f1"]],
        }
        espacios.append(esp)
        for j, t in enumerate(tipos):
            por_tipo.append({"metrica": metrica, "N": N, "semilla": semilla, "espacio": nombre, "m": m, "tipo": t,
                             "n_consultas": int(c["n_consultas_tipo"][j]),
                             "prec": float(c["prec_tipo"][j, ib]), "cob": float(c["cob_tipo"][j, ib]),
                             "f1": float(c["f1_tipo"][j, ib])})

    agrega("crudo", None, raw, D_raw)
    for nombre, m, D in proyecciones:
        if callable(D):          # matriz calculada bajo demanda (ahorra memoria en leave-one-out)
            D = D()
        agrega(nombre, m, radio.curvas_radio(D, yq, yb, rel, loo=loo), D)
        del D
    cuenta = {t: int(n) for t, n in zip(tipos, raw["n_consultas_tipo"])}
    return {"metrica": metrica, "N": N, "semilla": semilla, "n_consultas": int(q.size),
            "rel": [float(r) for r in rel], "rel_mejor_crudo": float(rel[ib]),
            "consultas_por_tipo": cuenta, "tipos_menos_10": [t for t, n in cuenta.items() if n < 10],
            "n_tipos": len(cuenta), "radio_region_mediano": float(np.median(radios_region)),
            "espacios": espacios, "por_tipo": por_tipo}


def agregar_resultados(args) -> None:
    partes = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(PARTES.glob("*.json"))]
    if not partes:
        return
    (OUT / "radio_proyecciones.json").write_text(json.dumps(
        {"parametros": {"n_regiones": args.n_regiones, "semillas": args.semillas, "N": args.N, "m": args.m},
         "partes": [{k: v for k, v in p.items() if k != "por_tipo"} for p in partes]}, indent=1), encoding="utf-8")
    campos = ["metrica", "N", "semilla", "espacio", "m", "tipo", "n_consultas", "prec", "cob", "f1"]
    with open(OUT / "radio_proyecciones_por_tipo.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=campos)
        w.writeheader()
        for p in partes:
            w.writerows(p["por_tipo"])
    log(f"agregado: {len(partes)} partes -> radio_proyecciones.json y radio_proyecciones_por_tipo.csv")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-regiones", type=int, default=1000)
    ap.add_argument("--semillas", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--N", type=int, nargs="+", default=[20, 50, 200])
    ap.add_argument("--m", type=int, nargs="+", default=[64, 256, 1024])
    ap.add_argument("--metricas", nargs="+", default=list(METRICAS), choices=METRICAS)
    ap.add_argument("--hilos", type=int, default=12)
    ap.add_argument("--rehacer", action="store_true", help="ignora las partes ya guardadas")
    args = ap.parse_args()
    PARTES.mkdir(parents=True, exist_ok=True)
    mmax = max(args.m)

    cache = an.load_cache(ROOT / "data" / "analisis")
    y = np.asarray(cache["y"])
    n = y.size
    allp = np.arange(n)
    log("preparando Z (log2 + z-score)")
    Z, info = an.fit_transform(cache["X"], allp, transform="log2")
    Z = Z.astype(np.float32)
    Zd = Z.astype(np.float64)
    U = an.unit_rows(Z)
    d = Z.shape[1]
    log(f"Z: {Z.shape} (genes usados {info['genes_usados']} de {info['genes_entrada']})")
    zn = (Zd ** 2).sum(1)
    pool = ThreadPoolExecutor(args.hilos)
    L1 = None
    if "manhattan" in args.metricas:
        L1 = l1_matriz(Zd, ROOT / "data" / "analisis" / "dist_l1.npy", pool)
        for i, j in np.random.default_rng(0).integers(0, n, (20, 2)):
            exacto = float(np.abs(Zd[i] - Zd[j]).sum())
            assert abs(float(L1[i, j]) - exacto) <= 1e-4 * exacto + 1e-3, (i, j)
        log("matriz L1 verificada contra 20 pares")
    rel = radio.REL_DEFECTO

    for s in args.semillas:
        pendientes = [(mt, N) for mt in args.metricas for N in args.N
                      if args.rehacer or not (PARTES / f"{mt}_N{N}_s{s}.json").exists()]
        if not pendientes:
            log(f"semilla {s}: todo hecho")
            continue
        log(f"semilla {s}: proyecciones")
        Om = np.random.default_rng(10_000 + s).standard_normal((d, mmax)).astype(np.float32)
        Yg = U @ Om                                   # coseno: RP y SimHash
        Ye = Z @ Om                                   # euclidiana: RP
        Yc = E2LSH(p=1, r=mmax, L=1, seed=s, rerank="none").projections(Z).astype(np.float32)  # Manhattan: Cauchy
        for mi, mt in enumerate(args.metricas):
            if not any(m == mt for m, _ in pendientes):
                continue
            Ns = [N for m, N in pendientes if m == mt]
            if mt == "coseno":
                centro = lambda a, b, t: normaliza((U[a] + t * (U[b] - U[a]))[None, :])[0]
                dist = lambda c: np.arccos(np.clip(U @ c, -1, 1))
            elif mt == "euclidiana":
                centro = lambda a, b, t: (Z[a] + t * (Z[b] - Z[a])).astype(np.float32)
                dist = lambda c: np.sqrt(np.maximum(zn + float((c.astype(np.float64) ** 2).sum()) - 2.0 * (Z @ c), 0.0))
            else:
                centro = lambda a, b, t: (Zd[a] + t * (Zd[b] - Zd[a]))
                dist = lambda c: l1_a_todos(c, Zd, pool)
            t0 = time.time()
            reg = radio.muestrear_regiones(n, centro, dist, Ns, args.n_regiones,
                                           np.random.default_rng([s, mi, 7]))
            log(f"semilla {s} {mt}: regiones listas ({time.time() - t0:.0f} s)")
            for N in Ns:
                t0 = time.time()
                q = reg[N]["consultas"]
                base = np.setdiff1d(allp, q)
                proy = []
                if mt == "coseno":
                    D_raw = d_angulo(U, q, base)
                    for m in args.m:
                        S = np.where(Yg[:, :m] >= 0, 1.0, -1.0).astype(np.float32)
                        ham = (m - S[q] @ S[base].T) / 2.0
                        proy.append(("simhash", m, (np.pi * ham / m).astype(np.float32)))
                    for m in args.m:
                        proy.append(("rp", m, d_angulo(normaliza(Yg[:, :m]), q, base)))
                elif mt == "euclidiana":
                    D_raw = d_euclid(Z, zn.astype(np.float32), q, base)
                    for m in args.m:
                        V = Ye[:, :m] / np.sqrt(m)
                        proy.append(("rp", m, d_euclid(V, (V.astype(np.float64) ** 2).sum(1).astype(np.float32), q, base)))
                else:
                    D_raw = np.asarray(L1[q][:, base], dtype=np.float32)
                    for m in args.m:
                        proy.append(("cauchy", m, d_cauchy(Yc, m, q, base, pool)))
                reg_json = evaluar(mt, N, s, q, reg[N]["radios"], y, D_raw, proy, rel, base)
                (PARTES / f"{mt}_N{N}_s{s}.json").write_text(json.dumps(reg_json), encoding="utf-8")
                e = {(x["espacio"], x["m"]): x for x in reg_json["espacios"]}
                resumen = " | ".join(f"{k[0]}{'' if k[1] is None else k[1]}: F1 {v['f1']:.3f} J {v['jaccard']:.2f}"
                                     for k, v in e.items())
                log(f"semilla {s} {mt} N={N}: {resumen} ({time.time() - t0:.0f} s)")
        del Yg, Ye, Yc
    agregar_resultados(args)


if __name__ == "__main__":
    main()
