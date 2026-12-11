"""Análisis pareado de predicciones fuera de muestra; nunca mezcla semillas."""
from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import confusion_matrix

EMPTY = "__SIN_PREDICCION__"


def mcnemar(y, exacto, lsh):
    """McNemar binomial exacto bilateral, con a/b/c/d según ENTREGA_KFOLD.md."""
    e, l = np.asarray(exacto) == np.asarray(y), np.asarray(lsh) == np.asarray(y)
    a, b, c, d = (int(x.sum()) for x in (e & l, e & ~l, ~e & l, ~e & ~l))
    return dict(a=a, b=b, c=c, d=d, discordantes=b+c,
                p_valor=float(binomtest(b, b+c, .5).pvalue) if b+c else 1.0)


def holm(p_values):
    """P-valores ajustados Holm, devueltos en el orden original."""
    p = np.asarray(p_values, dtype=float)
    if p.ndim != 1 or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('P-valores inválidos')
    order = np.argsort(p, kind='stable')
    adjusted = np.empty_like(p)
    adjusted[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return adjusted


def cargar(path):
    df = pd.read_csv(path, dtype={'patient_id': str, 'sample_id': str})
    ms = sorted(int(match[1]) for col in df.columns if (match := re.fullmatch(r'pred_lsh_m([1-9]\d*)', col)))
    cols = ['semilla', 'fold', 'patient_id', 'tipo_real', 'pred_exacto', 'n_candidatos']
    cols += [f'pred_lsh_m{m}' for m in ms] + [f'recall_m{m}' for m in ms]
    if not ms or df.empty or not set(cols).issubset(df) or df[cols].isna().any().any():
        raise ValueError('CSV k-fold vacío, incompleto o con valores faltantes')
    if df.duplicated(['semilla', 'patient_id']).any():
        raise ValueError('Paciente repetido dentro de una semilla')
    if not np.isfinite(df[['semilla','fold','n_candidatos']].to_numpy(dtype=float)).all():
        raise ValueError('Metadatos no finitos')
    for col in ['semilla','fold','n_candidatos']:
        if (df[col] < 0).any() or (df[col] % 1 != 0).any():
            raise ValueError(f'{col} debe contener enteros no negativos')
    seeds = sorted(df.semilla.unique().tolist())
    labels = sorted(df.tipo_real.unique().tolist())
    ref = None
    for seed, g in df.groupby('semilla'):
        fixed = g.set_index('patient_id').sort_index()[['fold', 'tipo_real', 'pred_exacto'] + (['sample_id'] if 'sample_id' in g else [])]
        if ref is None:
            ref = fixed
        elif not fixed.equals(ref):
            raise ValueError(f'Pacientes, folds, etiquetas o exacto distintos en semilla {seed}')
        if g.fold.nunique() < 2:
            raise ValueError('Se requieren predicciones de al menos dos folds')
        for col in ['pred_exacto'] + [f'pred_lsh_m{m}' for m in ms]:
            if not set(g[col]).issubset(set(labels) | ({EMPTY} if col != 'pred_exacto' else set())):
                raise ValueError(f'Etiquetas desconocidas en {col}')
        nbase = len(g) - g.groupby('fold').fold.transform('size')
        if (g.n_candidatos > nbase).any():
            raise ValueError('Número de candidatos mayor que la base')
    recalls = df[[f'recall_m{m}' for m in ms]].to_numpy(dtype=float)
    if not np.isfinite(recalls).all() or ((recalls < 0) | (recalls > 1)).any():
        raise ValueError('Recall@k fuera de [0,1]')
    return df, ms, seeds, labels


def dividir(a, b):
    """Convención zero_division=0; soportes y denominadores se exportan."""
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=np.asarray(b) != 0)


def metricas(cm):
    tp = np.diag(cm[:, :cm.shape[0]])
    soporte, predichos = cm.sum(axis=1), cm.sum(axis=0)[:cm.shape[0]]
    fn, fp = soporte-tp, predichos-tp
    tn = cm.sum()-tp-fn-fp
    return pd.DataFrame(dict(soporte=soporte, predichos=predichos, tp=tp, fp=fp, tn=tn, fn=fn,
                             precision=dividir(tp,tp+fp), sensibilidad=dividir(tp,tp+fn),
                             especificidad=dividir(tn,tn+fp), f1=dividir(2*tp,2*tp+fp+fn)))


def guardar_matriz(cm, labels, path):
    pd.DataFrame(cm, index=labels, columns=labels + ([EMPTY] if cm.shape[1]>len(labels) else [])).rename_axis('tipo_real').to_csv(path)


def umbral_sostenido(ms, rechazos):
    """Primer m evaluado sin rechazos en ese m NI en los superiores; None si no existe."""
    return next((m for i, m in enumerate(ms) if not any(rechazos[i:])), None)


def analizar(csv_path, out, resumen_path=None, alpha=.05):
    if not 0 < alpha < 1:
        raise ValueError('alpha debe estar entre 0 y 1')
    df, ms, seeds, labels = cargar(csv_path)
    out = Path(out)
    matrices = out / 'matrices_confusion'
    matrices.mkdir(parents=True, exist_ok=True)
    resumen = json.loads(Path(resumen_path).read_text(encoding='utf-8')) if resumen_path else None
    if resumen and (sorted(resumen['ms']) != ms or sorted(resumen['seeds']) != seeds or resumen['folds'] != df.fold.nunique()):
        raise ValueError('El resumen JSON no corresponde al CSV')
    globales, clases, tests_g, tests_c = [], [], [], []
    abstentions = any(df[f"pred_lsh_m{m}"].eq(EMPTY).any() for m in ms)
    matrix_labels = labels + ([EMPTY] if abstentions else [])
    def cm_for(y,pred):
        return confusion_matrix(y,pred,labels=matrix_labels)[:len(labels), :]
    for seed, g in df.groupby('semilla', sort=True):
        y, e = g.tipo_real.to_numpy(), g.pred_exacto.to_numpy()
        n = len(g)
        cm_e = cm_for(y, e)
        met_e = metricas(cm_e)
        norm_e = dividir(cm_e, cm_e.sum(axis=1, keepdims=True))
        if seed == seeds[0]:
            guardar_matriz(cm_e, labels, matrices/'exacto_absoluta.csv')
            guardar_matriz(norm_e, labels, matrices/'exacto_normalizada.csv')
        nbase = n-g.groupby('fold').fold.transform('size')
        for m in ms:
            l = g[f'pred_lsh_m{m}'].to_numpy()
            cm = cm_for(y, l)
            met = metricas(cm)
            norm = dividir(cm, cm.sum(axis=1, keepdims=True))
            key = dict(semilla=int(seed), m=m)
            acc_e, acc_l = np.mean(y==e), np.mean(y==l)
            row = dict(**key, n=n, accuracy_exacto=acc_e, accuracy_lsh=acc_l,
                       perdida_accuracy_pp=100*(acc_e-acc_l), recall_vecinos_lsh=g[f'recall_m{m}'].mean(),
                       concordancia_con_exacto=np.mean(e==l), fraccion_candidatos_media=(g.n_candidatos/nbase).mean())
            for col in ['precision','sensibilidad','especificidad','f1']:
                row[f'{col}_macro_exacto'] = met_e[col].mean()
                row[f'{col}_macro_lsh'] = met[col].mean()
            row['cobertura_lsh'] = float(np.mean(l != EMPTY))
            row['fraccion_menos_k'] = float(np.mean(g.n_candidatos < (resumen['k'] if resumen else 10)))
            if 'recall_candidatos' in g:
                row['recall_candidatos_medio'] = float(g.recall_candidatos.mean())
            if 'pred_candidatos_exactos' in g:
                cp=g.pred_candidatos_exactos.to_numpy()
                cm_cp=confusion_matrix(y,cp,labels=labels+[EMPTY])[:len(labels),:]
                row['f1_macro_candidatos_exactos']=float(metricas(cm_cp).f1.mean())
                row['accuracy_candidatos_exactos']=float(np.mean(cp==y))
            row['perdida_f1_macro_pp'] = 100*(row['f1_macro_exacto']-row['f1_macro_lsh'])
            if resumen:
                r = resumen['lsh'][str(seed)][str(m)]
                for actual, reported, tol in [(acc_e,resumen['exacto']['accuracy'],1e-10),(acc_l,r['accuracy'],1e-10),
                    (row['recall_vecinos_lsh'],r['recall_medio'],5.1e-5),
                    (row['concordancia_con_exacto'],r['concordancia_con_exacto'],1e-10),
                    (row['fraccion_candidatos_media'],r['fraccion_candidatos_media'],1e-10)]:
                    if not np.isclose(actual,reported,rtol=0,atol=tol):
                        raise ValueError(f'CSV y JSON inconsistentes en semilla={seed}, m={m}')
                row.update(memoria_firma_mb=np.mean(r['rerank_bytes_by_fold'])/1e6,
                           memoria_indice_mb=np.mean(r['index_bytes_by_fold'])/1e6,
                           tiempo_consulta_ms=1000*r['seconds_query']/n)
            globales.append(row)
            tests_g.append(dict(**key,n=n,perdida_accuracy_pp=row['perdida_accuracy_pp'], **mcnemar(y,e,l)))
            stem = f'lsh_s{seed}_m{m}'
            for suffix, mat in [('absoluta',cm),('normalizada',norm),('diferencia_absoluta',cm-cm_e),('diferencia_pp',100*(norm-norm_e))]:
                guardar_matriz(mat, labels, matrices/f'{stem}_{suffix}.csv')
            for i, label in enumerate(labels):
                mask = y == label
                cr = dict(**key, clase=label, soporte=int(mask.sum()))
                for col in ['predichos','tp','fp','tn','fn','precision','sensibilidad','especificidad','f1']:
                    cr[f'{col}_exacto'] = met_e.loc[i,col]
                    cr[f'{col}_lsh'] = met.loc[i,col]
                if 'pureza_vecinos_exactos' in g:
                    cr['pureza_vecinos_exactos']=float(g.loc[mask,'pureza_vecinos_exactos'].mean())
                    cr['margen_voto_exacto']=float(g.loc[mask,'margen_voto_exacto'].mean())
                if 'recall_candidatos' in g:
                    cr['recall_candidatos']=float(g.loc[mask,'recall_candidatos'].mean())
                cr['perdida_sensibilidad_pp'] = 100*(cr['sensibilidad_exacto']-cr['sensibilidad_lsh'])
                cr['perdida_f1_pp'] = 100*(cr['f1_exacto']-cr['f1_lsh'])
                clases.append(cr)
                tests_c.append(dict(**key,clase=label,soporte=int(mask.sum()),perdida_sensibilidad_pp=cr['perdida_sensibilidad_pp'], **mcnemar(y[mask],e[mask],l[mask])))
    G,C,TG,TC = map(pd.DataFrame,(globales,clases,tests_g,tests_c))
    # Corrección global suplementaria entre dimensiones; por clase, 33 por bloque.
    for table, group in [(TG,['semilla']),(TC,['semilla','m'])]:
        table['p_holm'] = table.groupby(group)['p_valor'].transform(holm)
        table['significativo'] = table.p_valor <= alpha
        table['significativo_holm'] = table.p_holm <= alpha
    S = G.drop(columns=['semilla','n']).groupby('m').agg(['mean','std','min','max'])
    S.columns = [f'{a}_{b}' for a,b in S.columns]
    CS = C.groupby(['m','clase']).agg(soporte=('soporte','first'), sensibilidad_exacto=('sensibilidad_exacto','first'),
         sensibilidad_lsh_media=('sensibilidad_lsh','mean'), sensibilidad_lsh_min=('sensibilidad_lsh','min'),
         perdida_sensibilidad_pp_media=('perdida_sensibilidad_pp','mean'), perdida_sensibilidad_pp_max=('perdida_sensibilidad_pp','max'),
         f1_exacto=('f1_exacto','first'), f1_lsh_media=('f1_lsh','mean'), perdida_f1_pp_max=('perdida_f1_pp','max')).reset_index()
    CS = CS.merge(TC.groupby(['m','clase']).significativo_holm.sum().rename('semillas_significativas_holm').reset_index(),on=['m','clase'])
    thresholds=[]
    for label in labels:
        t=TC[TC.clase==label]
        for seed in [*seeds,'todas']:
            q=t if seed=='todas' else t[t.semilla==seed]
            thresholds.append(dict(clase=label,semilla=seed,soporte=int(q.soporte.iloc[0]),
                m_sin_diferencias_detectadas=umbral_sostenido(ms,q.groupby('m').significativo_holm.any().reindex(ms).tolist())))
    tg_thresholds=[]
    for seed in [*seeds,'todas']:
        q=TG if seed=='todas' else TG[TG.semilla==seed]
        tg_thresholds.append(dict(semilla=seed, m_sin_diferencias_detectadas=umbral_sostenido(ms,q.groupby('m').significativo.any().reindex(ms).tolist()),
            m_sin_diferencias_detectadas_holm=umbral_sostenido(ms,q.groupby('m').significativo_holm.any().reindex(ms).tolist())))
    for name, table in [('metricas_globales',G),('metricas_por_clase',C),('resumen_global',S.reset_index()),('resumen_por_clase',CS),('mcnemar_global',TG),('mcnemar_por_clase',TC),('umbrales_por_clase',pd.DataFrame(thresholds)),('umbrales_globales',pd.DataFrame(tg_thresholds))]:
        table.to_csv(out/f'{name}.csv',index=False)
    meta=dict(alpha=alpha,ms=ms,seeds=[int(s) for s in seeds],clases=labels, columnas_matriz=matrix_labels, algoritmo=resumen.get("algorithm","simhash") if resumen else None, referencia=resumen.get("metric","cosine") if resumen else None,n_pacientes=len(df)//len(seeds),
              folds=int(df.fold.nunique()), csv=str(csv_path), resumen=str(resumen_path) if resumen_path else None,
              advertencias=['Predicciones OOF: bases de folds solapadas; inferencia exploratoria.', 'No mezclar semillas ni interpretar p>=alpha como equivalencia.', 'Holm por clase: familia de clases dentro de cada (semilla,m); global: familia de dimensiones dentro de cada semilla.', 'Umbral: primera dimensión evaluada sin rechazos en ella ni en mayores; vacío si no existe.'])
    (out/'metadata.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf-8')
    return meta
