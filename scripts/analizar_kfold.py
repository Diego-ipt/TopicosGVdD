"""Genera CSV y matrices de confusión a partir de predicciones k-fold ya guardadas."""
import argparse
from pathlib import Path
from tcgaknn.analisis_estadistico import analizar


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predicciones', type=Path, default=Path('results/kfold/predicciones_kfold.csv'))
    p.add_argument('--resumen', type=Path, help='JSON de tiempos y memoria; por defecto se busca resumen_m.json junto al CSV')
    p.add_argument('--sin-resumen', action='store_true', help='Analizar únicamente el CSV')
    p.add_argument('--out', type=Path, default=Path('results/kfold/estadisticas'))
    p.add_argument('--alpha', type=float, default=.05)
    a = p.parse_args()
    if a.resumen and a.sin_resumen:
        p.error('--resumen y --sin-resumen son excluyentes')
    r = a.resumen or a.predicciones.with_name('resumen_m.json')
    if a.sin_resumen or (a.resumen is None and not r.exists()):
        r = None
        print('Sin resumen JSON: no se incluirán memoria ni tiempo.')
    meta = analizar(a.predicciones,a.out,r,a.alpha)
    print(f"OK: {meta['n_pacientes']} pacientes, {len(meta['seeds'])} semillas, {len(meta['ms'])} dimensiones, {len(meta['clases'])} clases. Salida: {a.out}")

if __name__ == '__main__':
    main()
