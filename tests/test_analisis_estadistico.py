import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score
from tcgaknn.analisis_estadistico import mcnemar,holm,metricas,umbral_sostenido,analizar,cargar


def test_mcnemar():
    y=np.ones(8,dtype=int)
    assert mcnemar(y,[1]*8,[0]*8)==dict(a=0,b=8,c=0,d=0,discordantes=8,p_valor=2/256)
    assert mcnemar(y,y,y)['p_valor']==1
    assert mcnemar(y,[1]*4+[0]*4,[0]*4+[1]*4)['p_valor']==1


def test_holm():
    np.testing.assert_allclose(holm([.04,.001,.02,.03]),[.06,.004,.06,.06])
    np.testing.assert_allclose(holm([.8,.9,1]),[1,1,1])
    np.testing.assert_allclose(holm([.01,.01,.01]),[.03,.03,.03])
    with pytest.raises(ValueError): holm([np.nan])


def test_metricas():
    cm=np.array([[2,1,0],[1,1,0],[0,1,0]])
    met=metricas(cm)
    assert met.loc[0,'tp']==2 and met.loc[0,'fn']==1 and met.loc[0,'tn']==2
    assert met.loc[2,'precision']==0
    assert met.f1.mean()==pytest.approx(f1_score([0,0,0,1,1,2],[0,0,1,0,1,1],average='macro'))


def test_umbral():
    assert umbral_sostenido([64,128,256,512],[True,False,True,False])==512
    assert umbral_sostenido([64,128],[False,True]) is None
    assert umbral_sostenido([64,128],[False,False])==64


def fixture_csv(tmp_path):
    rows=[]
    for seed in [2026,2027]:
        for i,y in enumerate(['A','A','B','B']):
            rows.append(dict(semilla=seed,fold=i%2,patient_id=str(i),tipo_real=y,pred_exacto=y,pred_lsh_m64='A',pred_lsh_m128=y,recall_m64=.5,recall_m128=1,n_candidatos=2))
    path=tmp_path/'pred.csv'; pd.DataFrame(rows).to_csv(path,index=False); return path


def test_pipeline(tmp_path):
    path=fixture_csv(tmp_path); out=tmp_path/'out'; meta=analizar(path,out)
    assert meta['n_pacientes']==4
    g=pd.read_csv(out/'mcnemar_global.csv'); c=pd.read_csv(out/'mcnemar_por_clase.csv')
    assert len(g)==4 and len(c)==8
    assert g[g.m==64].b.tolist()==[2,2]
    assert g[g.m==64].c.tolist()==[0,0]
    assert pd.read_csv(out/'matrices_confusion/exacto_absoluta.csv',index_col=0).to_numpy().sum()==4
    assert pd.read_csv(out/'matrices_confusion/lsh_s2026_m64_diferencia_absoluta.csv',index_col=0).to_numpy().sum()==0
    assert pd.read_csv(out/'metricas_globales.csv').query('m == 128').f1_macro_lsh.eq(1).all()


def test_rechaza_duplicados(tmp_path):
    path=fixture_csv(tmp_path); d=pd.read_csv(path); pd.concat([d,d.iloc[[0]]]).to_csv(path,index=False)
    with pytest.raises(ValueError,match='repetido'): cargar(path)


def test_rechaza_exacto_inconsistente(tmp_path):
    path=fixture_csv(tmp_path); d=pd.read_csv(path); d.loc[4,'pred_exacto']='B'; d.to_csv(path,index=False)
    with pytest.raises(ValueError,match='distintos'): cargar(path)
