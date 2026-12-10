"""Genera figuras PNG y SVG desde la salida de analizar_kfold.py (sin recalcular LSH)."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
import numpy as np
import pandas as pd


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=Path('results/kfold/estadisticas'))
    p.add_argument('--out',type=Path,help='Por defecto: <data>/figuras')
    p.add_argument('--matrices',choices=['seleccion','todas','ninguna'],default='seleccion')
    p.add_argument('--semilla',type=int,help='Semilla para las matrices seleccionadas (por defecto, la primera)')
    p.add_argument('--ms',type=int,nargs='+',help='Dimensiones para matrices seleccionadas (por defecto: 64, 512, 4096, si existen)')
    a=p.parse_args()
    out=a.out or a.data/'figuras'; out.mkdir(parents=True,exist_ok=True)
    meta=json.loads((a.data/'metadata.json').read_text(encoding='utf-8'))
    ms=meta['ms']; seeds=meta['seeds']; labels=meta['clases']; alpha=meta['alpha']
    G=pd.read_csv(a.data/'metricas_globales.csv'); T=pd.read_csv(a.data/'mcnemar_global.csv')
    C=pd.read_csv(a.data/'resumen_por_clase.csv'); TC=pd.read_csv(a.data/'mcnemar_por_clase.csv')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'svg.fonttype':'none'})
    colors=['#2a78d6','#eb6834','#28856a']
    def save(fig,name):
        for ext in ('png','svg'):
            fig.savefig(out/f'{name}.{ext}',dpi=220,bbox_inches='tight')
        plt.close(fig)
    def axis_m(ax):
        ax.set_xscale('log',base=2); ax.set_xticks(ms,labels=[str(m) for m in ms]); ax.set_xlabel('Dimensión de re-ranking m'); ax.grid(alpha=.22)
    def quality(metric,name,label):
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
        v=G.groupby('m')[metric+'_lsh']; avg=v.mean().reindex(ms)*100
        ax.fill_between(ms,v.min().reindex(ms)*100,v.max().reindex(ms)*100,alpha=.15,color=colors[0],label='Rango entre semillas')
        ax.plot(ms,avg,'o-',color=colors[0],label='LSH: media')
        ax.axhline(G[metric+'_exacto'].iloc[0]*100,color=colors[1],ls='--',label='k-NN exacto')
        axis_m(ax); ax.set_ylabel(label+' (%)'); ax.set_title(label+' frente a la dimensión'); ax.legend(); save(fig,name)
    quality('f1_macro','f1_macro_vs_m','F1-macro')
    quality('accuracy','accuracy_vs_m','Accuracy')
    quality('sensibilidad_macro','sensibilidad_macro_vs_m','Sensibilidad macro')
    fig,axs=plt.subplots(1,2,figsize=(12,4.8),layout='constrained',sharey=True)
    for ax,col,title in zip(axs,['p_valor','p_holm'],['Sin ajuste','Holm entre dimensiones']):
        for i,s in enumerate(seeds):
            g=T[T.semilla==s].sort_values('m'); ax.plot(g.m,np.maximum(g[col],np.finfo(float).tiny),'o-',label=str(s),color=colors[i%len(colors)])
        ax.axhline(alpha,ls='--',color='#555555',label=f'α = {alpha:g}'); ax.set_yscale('log'); axis_m(ax); ax.set_title(title)
    axs[0].set_ylabel('p-valor (escala log)'); axs[1].legend(); fig.suptitle('McNemar global por semilla'); save(fig,'mcnemar_global_vs_m')
    fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
    for i,s in enumerate(seeds):
        g=TC[TC.semilla==s].groupby('m').significativo_holm.sum().reindex(ms)
        ax.plot(ms,g,'o-',label=str(s),color=colors[i%len(colors)])
    axis_m(ax); ax.set_ylabel('Número de clases'); ax.set_ylim(bottom=-.3); ax.set_title('Clases con diferencia significativa (Holm)'); ax.legend(); save(fig,'clases_significativas_vs_m')
    def heat(col,title,name,count=False):
        arr=C.pivot(index='clase',columns='m',values=col).reindex(index=labels,columns=ms).to_numpy()
        fig,ax=plt.subplots(figsize=(9,max(7,len(labels)*.29)),layout='constrained')
        if count:
            cmap=ListedColormap(plt.cm.Oranges(np.linspace(.04,.95,len(seeds)+1)))
            im=ax.imshow(arr,aspect='auto',cmap=cmap,norm=BoundaryNorm(np.arange(-.5,len(seeds)+1.5),cmap.N))
            fig.colorbar(im,ax=ax,ticks=range(len(seeds)+1),label='Semillas con rechazo')
        else:
            lim=max(1,float(np.max(np.abs(arr)))); im=ax.imshow(arr,aspect='auto',cmap='RdBu_r',norm=TwoSlopeNorm(vcenter=0,vmin=-lim,vmax=lim))
            fig.colorbar(im,ax=ax,label='Pérdida (puntos porcentuales)')
        ax.set_xticks(range(len(ms)),ms); ax.set_yticks(range(len(labels)),labels); ax.set_xlabel('Dimensión m'); ax.set_title(title)
        for i in range(len(labels)):
            for j in range(len(ms)):
                val=arr[i,j]; txt=f'{val:.0f}' if count else f'{val:.1f}'
                ax.text(j,i,txt,ha='center',va='center',fontsize=7,color='white' if (val>=len(seeds)*.75 if count else abs(val)>lim*.65) else '#222222')
        save(fig,name)
    heat('semillas_significativas_holm','McNemar por clase + Holm: número de semillas con rechazo','holm_por_clase',True)
    heat('perdida_sensibilidad_pp_media','Pérdida media de sensibilidad: exacto − LSH','perdida_sensibilidad_media')
    heat('perdida_sensibilidad_pp_max','Mayor pérdida de sensibilidad entre semillas: exacto − LSH','perdida_sensibilidad_max')
    heat('perdida_f1_pp_max','Mayor pérdida de F1 entre semillas: exacto − LSH','perdida_f1_max')
    for col,label,name in [('memoria_indice_mb','Memoria del índice por fold (MB)','f1_vs_memoria'),('tiempo_consulta_ms','Tiempo medio por consulta LSH (ms)','f1_vs_tiempo')]:
        if col not in G: continue
        g=G.groupby('m')[[col,'f1_macro_lsh']].mean().reindex(ms)
        fig,ax=plt.subplots(figsize=(8,4.6),layout='constrained')
        ax.plot(g[col],100*g.f1_macro_lsh,'o-',color=colors[0]); ax.set_xscale('log'); ax.axhline(100*G.f1_macro_exacto.iloc[0],ls='--',color=colors[1],label='k-NN exacto (calidad)')
        for m,r in g.iterrows(): ax.annotate(str(m),(r[col],100*r.f1_macro_lsh),xytext=(4,-13),textcoords='offset points',fontsize=9)
        ax.set_xlabel(label); ax.set_ylabel('F1-macro (%)'); ax.set_title('Compromiso entre calidad y coste'); ax.grid(alpha=.22); ax.legend(); save(fig,name)
    if a.matrices!='ninguna':
        matrix_dir=a.data/'matrices_confusion'; (out/'matrices_confusion').mkdir(exist_ok=True)
        seed=a.semilla if a.semilla is not None else seeds[0]
        selected=a.ms or [m for m in ms if m in (64,512,4096)] or [ms[0],ms[-1]]
        if seed not in seeds or not set(selected).issubset(ms): p.error('Semilla o m inexistente en los resultados')
        def matrix_plot(stem,title,suffix):
            cols=meta.get('columnas_matriz',labels)
            arr=pd.read_csv(matrix_dir/f'{stem}_{suffix}.csv',index_col=0).reindex(index=labels,columns=cols).to_numpy()
            fig,ax=plt.subplots(figsize=(10.5,9.5),layout='constrained')
            if suffix=='diferencia_pp':
                lim=max(1,float(np.abs(arr).max())); im=ax.imshow(arr,cmap='RdBu_r',vmin=-lim,vmax=lim); cbl='LSH − exacto (pp)'
            elif suffix=='normalizada':
                im=ax.imshow(arr*100,cmap='Blues',vmin=0,vmax=100); cbl='% de la clase real'
            else:
                im=ax.imshow(arr,cmap='Blues',vmin=0); cbl='Pacientes'
            ax.set_xticks(range(len(cols)),cols,rotation=90,fontsize=8); ax.set_yticks(range(len(labels)),labels,fontsize=8)
            ax.set_xlabel('Clase predicha'); ax.set_ylabel('Clase real'); ax.set_title(title); fig.colorbar(im,ax=ax,shrink=.8,label=cbl); save(fig,f'matrices_confusion/{stem}_{suffix}')
        for suffix in ['absoluta','normalizada']: matrix_plot('exacto','k-NN exacto: '+suffix,suffix)
        pairs=[(s,m) for s in seeds for m in ms] if a.matrices=='todas' else [(seed,m) for m in sorted(set(selected))]
        for s,m in pairs:
            for suffix in ['absoluta','normalizada','diferencia_pp']:
                matrix_plot(f'lsh_s{s}_m{m}',f'LSH · semilla {s} · m={m} · {suffix}',suffix)
    print(f'OK: figuras en {out}')

if __name__=='__main__':
    main()
