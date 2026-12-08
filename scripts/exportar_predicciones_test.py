"""Exporta por paciente las predicciones del TEST ya ejecutado (configuraciones congeladas).

Reconstruye, con el mismo código del protocolo y la semilla registrada, las predicciones del
k-NN exacto y de LSH (configuración congelada) para un tamaño de base, y verifica que la
accuracy coincida con results/escalabilidad/test_final.json antes de escribir nada.
No ajusta parámetros ni modifica resultados existentes.

El CSV usa las mismas columnas que predicciones_kfold.csv (con fold = "test"), para que el
script de análisis pueda probarse con él.

Uso:
    python scripts/exportar_predicciones_test.py --data data/processed \
        --out results/escalabilidad/predicciones_test_n6459.csv --n 6459
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from tcgaknn import experimento_streaming as ex
from tcgaknn.algoritmos.evaluacion import knn_vote


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--results", type=Path, default=Path("results/escalabilidad"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--n", type=int, default=6459)
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    sel = json.loads((args.results / "configuraciones_congeladas.json").read_text(encoding="utf-8"))
    test = json.loads((args.results / "test_final.json").read_text(encoding="utf-8"))
    block = [b for b in sel["selected_by_size"] if b["n"] == args.n][0]
    cfg = [e["config"] for e in block["selected"] if e["config"]["method"] == "lsh"][0]
    registered = [b for b in test["results"] if b["n"] == args.n][0]
    acc_lsh = [r["metrics"]["accuracy"] for r in registered["results"] if r["config"] == cfg][0]
    acc_exact = registered["exact_classification"]["cosine"]["accuracy"]

    data = ex._phase(args.data, "test", verify_hash=False)
    q, base = data["query"], data["order"][:args.n]
    ya, yq = data["labels"][base], data["labels"][q]
    truth, _, _ = ex._truth(data, args.n, args.k, "cosine")
    pred_exact = knn_vote(truth, ya)
    query_fn, _, _ = ex._build(cfg, data, args.n, 1)
    ids, _, _ = ex._timed_queries(query_fn, len(q), args.k, warmup=0)
    pred_lsh = knn_vote(ids, ya)
    if abs(float(np.mean(pred_exact == yq)) - acc_exact) > 1e-12 or abs(float(np.mean(pred_lsh == yq)) - acc_lsh) > 1e-12:
        raise SystemExit("Las predicciones reconstruidas no coinciden con test_final.json; no se escribe el CSV")

    spl = np.load(args.data / "splits.npz", allow_pickle=False)
    m = int(cfg["m"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["fold", "semilla", "fila", "patient_id", "sample_id", "tipo_real", "pred_exacto", f"pred_lsh_m{m}"])
        for i, row in enumerate(q):
            w.writerow(["test", cfg["seed"], int(row), str(spl["patient_ids"][row]), str(spl["sample_ids"][row]),
                        str(yq[i]), str(pred_exact[i]), str(pred_lsh[i])])
    print(f"OK: {len(q)} filas · LSH {cfg['L']}×{cfg['r']} m={m} · accuracy exacto {acc_exact:.4f}, "
          f"LSH {acc_lsh:.4f} (verificadas) → {args.out}")


if __name__ == "__main__":
    main()
