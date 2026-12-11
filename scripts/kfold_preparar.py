"""Prepara el k-fold estratificado en streaming (una lectura de A1 por semilla de proyección).

Ejemplos:
    # semilla principal, con k-NN exacto por fold
    python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2026
    # semillas adicionales: solo proyecciones (el exacto no depende de la semilla)
    python scripts/kfold_preparar.py data/raw --out data/kfold --cols 4096 --lsh-seed 2027 --no-exact
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from tcgaknn.kfold_streaming import prepare_kfold_streaming


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, help="carpeta con A1, A2 y A3")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--fold-seed", type=int, default=2026)
    ap.add_argument("--lsh-seed", type=int, default=2026)
    ap.add_argument("--cols", type=int, default=4096, help="columnas de proyección (= m máximo)")
    ap.add_argument("--p", type=int, choices=[1, 2], help="Preparar E2LSH p-estable; sin esta opción conserva SimHash")
    ap.add_argument("--no-exact", action="store_true", help="no acumular el Gram exacto (pasadas de semillas extra)")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--max-genes", type=int, default=None, help="solo para pruebas rápidas")
    args = ap.parse_args()
    meta = prepare_kfold_streaming(args.raw, args.out, k=args.k, fold_seed=args.fold_seed, lsh_seed=args.lsh_seed,
                                   cols=args.cols, with_exact=not args.no_exact, batch_size=args.batch_size,
                                   max_genes=args.max_genes, log=print, p=args.p)
    print(json.dumps({key: meta[key] for key in ("cohort_total", "fold_sizes", "genes_read")}, ensure_ascii=False))
    print(json.dumps(meta["passes"][str(args.lsh_seed)], ensure_ascii=False))


if __name__ == "__main__":
    main()
