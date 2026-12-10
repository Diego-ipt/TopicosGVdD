"""Compara los tres k-fold ya ejecutados; no vuelve a leer A1 ni a ejecutar LSH."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tcgaknn.analisis_estadistico import cargar

NAMES={'simhash':'SimHash','p2':'P-estable p=2','p1':'P-estable p=1'}
METRICS={'simhash':'coseno','p2':'coseno','p1':'Manhattan'}
PAIRS=[('READ','COAD'),('COAD','READ'),('GBM','LGG'),('LGG','GBM'),('PRAD','LAML'),('LAML','PRAD')]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--simhash',type=Path,default=Path('results/kfold'))
    p.add_argument('--p2',type=Path,default=Path('results/kfold_pstable/p2'))
    p.add_argument('--p1',type=Path,default=Path('results/kfold_pstable/p1'))
    p.add_argument('--out',type=Path,default=Path('results/kfold_comparacion'))
    p.add_argument('--separabilidad',type=Path,help='CSV opcional: clase,f1_radio (0..1),grupo (opcional)')
    a=p.parse_args(); a.out.mkdir(parents=True,exist_ok=True); figures=a.out/'figuras'; figures.mkdir(exist_ok=True)
    datasets={}; tables={}; reference=None; meta_ref=None; exact_cos=None
    for key,path in [('simhash',a.simhash),('p2',a.p2),('p1',a.p1)]:
        df,ms,seeds,labels=cargar(path/'predicciones_kfold.csv')
        cols=['fold','tipo_real']+(['sample_id'] if 'sample_id' in df else [])
        identities=df.set_index(['semilla','patient_id']).sort_index()[cols]
        if reference is None: reference=identities; meta_ref=(ms,seeds,labels); exact_cos=df.set_index(['semilla','patient_id']).sort_index().pred_exacto
        elif not reference.equals(identities) or (ms,seeds,labels)!=meta_ref: raise ValueError('Los experimentos deben compartir cohortes, folds, semillas y dimensiones')
        if key=='p2' and not exact_cos.equals(df.set_index(['semilla','patient_id']).sort_index().pred_exacto): raise ValueError('Exacto coseno no coincide')
        datasets[key]=df
        for name in ['metricas_globales','metricas_por_clase','resumen_global','resumen_por_clase','mcnemar_global','mcnemar_por_clase','umbrales_globales','umbrales_por_clase']:
            t=pd.read_csv(path/'estadisticas'/f'{name}.csv'); t.insert(0,'referencia',METRICS[key]); t.insert(0,'algoritmo',key); tables.setdefault(name,[]).append(t)
    for name,ts in tables.items(): pd.concat(ts,ignore_index=True).to_csv(a.out/f'{name}_comparados.csv',index=False)
    G=pd.concat(tables['metricas_globales'],ignore_index=True); C=pd.concat(tables['metricas_por_clase'],ignore_index=True)
    # Pureza local y margen del voto del exacto: p2 y SimHash comparten exactamente el mismo espacio de referencia.
    difficulty=[]; confusion=[]
    for key,df in datasets.items():
        geom=datasets['p2'] if key=='simhash' else df
        fixed=geom[geom.semilla==min(seeds)]
        by=fixed.groupby('tipo_real')[['pureza_vecinos_exactos','margen_voto_exacto']].mean().reset_index().rename(columns={'tipo_real':'clase'}) if {'pureza_vecinos_exactos','margen_voto_exacto'}<=set(fixed) else None
        t=C[C.algoritmo==key].groupby(['m','clase']).agg(soporte=('soporte','first'),f1_exacto=('f1_exacto','first'),sensibilidad_exacto=('sensibilidad_exacto','first'),f1_lsh=('f1_lsh','mean'),perdida_f1_pp=('perdida_f1_pp','mean'),perdida_sensibilidad_pp=('perdida_sensibilidad_pp','mean'),perdida_sensibilidad_max_pp=('perdida_sensibilidad_pp','max')).reset_index()
        if by is not None: t=t.merge(by,on='clase',validate='many_to_one')
        t.insert(0,'algoritmo',key); t.insert(1,'referencia',METRICS[key]); difficulty.append(t)
        for seed,g in df.groupby('semilla'):
            for source,dest in PAIRS:
                if source not in labels or dest not in labels: continue
                subset=g[g.tipo_real==source]; baseline=float(subset.pred_exacto.eq(dest).mean())
                for m in ms:
                    rate=float(subset[f'pred_lsh_m{m}'].eq(dest).mean()); confusion.append(dict(algoritmo=key,referencia=METRICS[key],semilla=seed,m=m,real=source,predicha=dest,soporte=len(subset),tasa_exacto=baseline,tasa_lsh=rate,diferencia_pp=100*(rate-baseline)))
    D=pd.concat(difficulty,ignore_index=True)
    if a.separabilidad:
        S=pd.read_csv(a.separabilidad); required={'clase','f1_radio'}
        if not required<=set(S) or S.clase.duplicated().any() or not S.f1_radio.between(0,1).all() or not set(S.clase)<=set(labels): raise ValueError('Separabilidad inválida')
        D=D.merge(S,on='clase',how='left',validate='many_to_one')
    D.to_csv(a.out/'dificultad_y_perdida.csv',index=False)
    P=pd.DataFrame(confusion,columns=['algoritmo','referencia','semilla','m','real','predicha','soporte','tasa_exacto','tasa_lsh','diferencia_pp']); P.to_csv(a.out/'confusiones_pares.csv',index=False)
    corr=[]
    for (key,m),g in D.groupby(['algoritmo','m']):
        for x in ['f1_exacto','sensibilidad_exacto','pureza_vecinos_exactos','margen_voto_exacto','f1_radio']:
            if x not in g: continue
            for y in ['perdida_f1_pp','perdida_sensibilidad_pp']:
                v=g[[x,y]].dropna(); rho=np.nan
                if len(v)>2 and v[x].nunique()>1 and v[y].nunique()>1: rho=float(spearmanr(v[x],v[y]).statistic)
                corr.append(dict(algoritmo=key,m=m,variable=x,perdida=y,n_clases=len(v),rho_spearman_descriptivo=rho,cobertura_completa=len(v)==len(labels)))
    pd.DataFrame(corr).to_csv(a.out/'correlaciones_descriptivas.csv',index=False)
    if 'grupo' in D:
        D.dropna(subset=['grupo']).groupby(['algoritmo','m','grupo'])[['f1_exacto','f1_lsh','perdida_f1_pp','perdida_sensibilidad_pp']].agg(['mean','count']).to_csv(a.out/'grupos_separabilidad_descriptivos.csv')
    def save(fig,name):
        for ext in ('png','svg'): fig.savefig(figures/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    def axis(ax): ax.set_xscale('log',base=2); ax.set_xticks(ms,labels=[str(m) for m in ms]); ax.set_xlabel('Dimensión de re-ranking m'); ax.grid(alpha=.2)
    def curve(col,title,ylabel,scale=100,baseline=None):
        if col not in G or G[col].isna().all(): return
        fig,ax=plt.subplots(figsize=(8,4.5),layout='constrained')
        for key,g in G.groupby('algoritmo',sort=False):
            if g[col].isna().all(): continue
            h=g.groupby('m')[col]; mean=h.mean().reindex(ms)*scale; lo=h.min().reindex(ms)*scale; hi=h.max().reindex(ms)*scale
            line,=ax.plot(ms,mean,'o-',label=NAMES[key]); ax.fill_between(ms,lo,hi,color=line.get_color(),alpha=.12)
            if baseline and (key!='p2'): ax.axhline(float(g[baseline].iloc[0])*scale,ls='--',color=line.get_color(),label=f'Exacto {METRICS[key]}')
        axis(ax); ax.set_title(title); ax.set_ylabel(ylabel); ax.legend(fontsize=8); save(fig,col)
    curve('f1_macro_lsh','F1-macro frente a la dimensión','F1-macro (%)',baseline='f1_macro_exacto')
    curve('accuracy_lsh','Accuracy frente a la dimensión','Accuracy (%)',baseline='accuracy_exacto')
    curve('perdida_f1_macro_pp','Pérdida de F1 respecto de su propio exacto','Puntos porcentuales',1)
    curve('recall_vecinos_lsh','Recall@10 respecto de su propia métrica','Recall (%)')
    curve('recall_candidatos_medio','Techo de recuperación (si fue medido)','Recall candidatos (%)')
    curve('fraccion_candidatos_media','Fracción media de candidatos','% de la base')
    curve('memoria_indice_mb','Memoria del índice (sin matriz de proyección)','MB',1)
    curve('tiempo_consulta_ms','Tiempo registrado de consulta (no end-to-end)','ms',1)
    for key,g in D.groupby('algoritmo'):
        for m in sorted(set([ms[0],ms[-1],*([512] if 512 in ms else [])])):
            h=g[g.m==m]; fig,ax=plt.subplots(figsize=(7,5),layout='constrained'); ax.scatter(100*h.f1_exacto,h.perdida_f1_pp,s=15+100*h.soporte/h.soporte.max(),alpha=.8)
            for row in h.itertuples(): ax.annotate(row.clase,(100*row.f1_exacto,row.perdida_f1_pp),fontsize=7,xytext=(3,3),textcoords='offset points')
            ax.axhline(0,ls='--',color='gray'); ax.set(xlabel='F1 exacto (%)',ylabel='Pérdida de F1 (pp)',title=f'{NAMES[key]}: dificultad y compresión, m={m}'); ax.grid(alpha=.2); save(fig,f'dificultad_{key}_m{m}')
        if 'pureza_vecinos_exactos' in g:
            m=ms[0]; h=g[g.m==m]; fig,ax=plt.subplots(figsize=(7,5),layout='constrained'); ax.scatter(100*h.pureza_vecinos_exactos,h.perdida_f1_pp,s=15+100*h.soporte/h.soporte.max(),alpha=.8)
            for row in h.itertuples(): ax.annotate(row.clase,(100*row.pureza_vecinos_exactos,row.perdida_f1_pp),fontsize=7,xytext=(3,3),textcoords='offset points')
            ax.set(xlabel='Pureza de los 10 vecinos exactos (%)',ylabel='Pérdida F1 (pp)',title=f'{NAMES[key]}: separabilidad local, m={m}'); ax.grid(alpha=.2); save(fig,f'pureza_{key}_m{m}')
    if 'f1_radio' in D:
        for key,g in D.groupby('algoritmo'):
            for m in sorted(set([ms[0],ms[-1],*([512] if 512 in ms else [])])):
                h=g[g.m==m].dropna(subset=['f1_radio'])
                fig,ax=plt.subplots(figsize=(7,5),layout='constrained')
                ax.scatter(100*h.f1_radio,h.perdida_f1_pp,s=15+100*h.soporte/h.soporte.max(),alpha=.8)
                for row in h.itertuples(): ax.annotate(row.clase,(100*row.f1_radio,row.perdida_f1_pp),fontsize=7,xytext=(3,3),textcoords='offset points')
                ax.axhline(0,ls='--',color='gray'); ax.set(xlabel='F1 de búsqueda por radio (PPT, coseno, %)',ylabel='Pérdida F1 de clasificación (pp)',title=f'{NAMES[key]}: separabilidad, m={m} ({len(h)} clases)'); ax.grid(alpha=.2); save(fig,f'radio_{key}_m{m}')
        if 'grupo' in D:
            for key,g in D.dropna(subset=['grupo']).groupby('algoritmo'):
                fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
                for group,h in g.groupby('grupo'):
                    ax.plot(ms,h.groupby('m').perdida_f1_pp.mean().reindex(ms),'o-',label=f'{group} ({h.clase.nunique()} clases)')
                axis(ax); ax.set_ylabel('Pérdida media de F1 (pp)'); ax.set_title(f'{NAMES[key]}: grupos de separabilidad del PPT'); ax.legend(); save(fig,f'grupos_separabilidad_{key}')
    for (src,dst),g in P.groupby(['real','predicha']):
        fig,ax=plt.subplots(figsize=(7,4.5),layout='constrained')
        for key,h in g.groupby('algoritmo',sort=False):
            line,=ax.plot(ms,100*h.groupby('m').tasa_lsh.mean().reindex(ms),'o-',label=NAMES[key]);
            if key!='p2': ax.axhline(100*h.tasa_exacto.iloc[0],ls='--',color=line.get_color(),label=f'Exacto {METRICS[key]}')
        axis(ax); ax.set_ylabel('% de la clase real'); ax.set_title(f'Confusión {src} → {dst}'); ax.legend(fontsize=8); save(fig,f'confusion_{src}_{dst}')
    (a.out/'metadata.json').write_text(json.dumps(dict(ms=ms,seeds=seeds,clases=labels,referencias=METRICS,advertencias=['Correlaciones descriptivas, no prueba causal ni inferencial.','Las referencias exactas difieren para p1; recall no mide identidad de vecinos entre métricas.','No mezclar semillas; Holm por método, semilla y dimensión.','K-fold exploratorio; no equivalencia estadística.']),ensure_ascii=False,indent=2))
    print('OK:',a.out)
if __name__=='__main__': main()
