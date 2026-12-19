# ruff: noqa: E401, E501, E701, E702, E741, I001
"""Build PV-NAL pair table. Evidence strictly <= 2023-03-09 (OnSIDES 20230309 labels, OFFSIDES FAERS<=2014, Hetionet 2017, RxClass ATC current-membership).
Target: ADE added to a version-updated label of the ingredient in 20230309 -> 20240312 (same code v2.0.0), absent from all 2023 labels of the ingredient.
This belongs to the earlier PV-NAL benchmark, not to the adverse-event Signal study, and it does not run from this repository alone:
it reads positives_revision_v20240312.csv (no builder available), hetionet_binds.json (no builder available) and OFFSIDES.csv.gz
(licence unverified, do not redistribute anything derived from it). See docs/faers-kb.md.
Usage: python pvnal_build.py [data_root]   (default: data)"""
import pandas as pd, numpy as np, json, collections, sys
D=(sys.argv[1] if len(sys.argv)>1 else 'data').rstrip('/')+'/pvnal/'
a=pd.read_csv(D+'20230309/adverse_reactions_active_labels.csv.gz'); b=pd.read_csv(D+'20240312/adverse_reactions_active_labels.csv.gz')
a=a[a.num_ingredients==1].copy(); b=b[b.num_ingredients==1].copy()
for x in (a,b): x['ing']=x.ingredients_rxcuis.astype(str)
names=a.drop_duplicates('ing').set_index('ing').ingredients_names.to_dict()
lab23=a.groupby('ing').pt_meddra_id.agg(set).to_dict(); lab24=b.groupby('ing').pt_meddra_id.agg(set).to_dict()
term=dict(zip(a.pt_meddra_id,a.pt_meddra_term)); term.update(dict(zip(b.pt_meddra_id,b.pt_meddra_term)))
va=a.groupby('set_id').spl_version.max(); vb=b.groupby('set_id').spl_version.max()
up=set(va.index[(va.reindex(vb.index).reindex(va.index)<vb.reindex(va.index))].tolist()) if False else {s for s in set(va.index)&set(vb.index) if vb[s]>va[s]}
risk=sorted(set(a[a.set_id.isin(up)].ing)&set(lab24))
atc=json.load(open(D+'atc.json')); atc={k:v for k,v in atc.items() if v}
risk=[d for d in risk if d in atc]
P=pd.read_csv(D+'positives_revision_v20240312.csv'); P['ing']=P.ing.astype(str); pos=set(zip(P.ing,P.pt_meddra_id))
# ADE universe: PTs on >=5 ingredients' 2023 labels
cnt=collections.Counter(m for s in lab23.values() for m in s); ades=sorted(m for m,c in cnt.items() if c>=5)
N=len(lab23); print('risk drugs',len(risk),'ades',len(ades),'all 2023 ings',N)
# taxonomy sibling sets (2023-labelled ingredients with ATC)
lab_ings=[d for d in lab23 if d in atc]
by4=collections.defaultdict(set); by3=collections.defaultdict(set)
for d in lab_ings:
    for c in atc[d]: by4[c].add(d); by3[c[:4]].add(d)
# Hetionet targets by name
h=json.load(open(D+'hetionet_binds.json')); n2db={v.lower():k for k,v in h['comp'].items()}
tg=collections.defaultdict(set)
for c,g in h['binds']: tg[c].add(g)
dtg={d:tg.get(n2db.get(names[d].lower()),set()) for d in lab23}
byg=collections.defaultdict(set)
for d,G in dtg.items():
    for g in G: byg[g].add(d)
print('drugs with targets', sum(1 for d in risk if dtg[d]), '/', len(risk))
# OFFSIDES
off=pd.read_csv(D+'OFFSIDES.csv.gz',usecols=['drug_rxnorn_id','condition_meddra_id','A','B','C','D'],dtype=str)
for c in ['drug_rxnorn_id','condition_meddra_id','A','B','C','D']: off[c]=pd.to_numeric(off[c],errors='coerce')
off=off.dropna(); off['drug_rxnorn_id']=off.drug_rxnorn_id.astype(int); off['condition_meddra_id']=off.condition_meddra_id.astype(int)
off['ing']=off.drug_rxnorn_id.astype(str); off=off[off.ing.isin(set(risk))&off.condition_meddra_id.isin(set(ades))]
off=off.groupby(['ing','condition_meddra_id'])[['A','B','C','D']].sum().reset_index()
offd={(r.ing,r.condition_meddra_id):(r.A,r.B,r.C,r.D) for r in off.itertuples()}
print('offsides pairs in universe',len(offd), 'drugs covered', off.ing.nunique())
rows=[]
for d in risk:
    s4=set().union(*[by4[c] for c in atc[d]])-{d}; s3=set().union(*[by3[c[:4]] for c in atc[d]])-{d}
    sg=set().union(*[byg[g] for g in dtg[d]])-{d} if dtg[d] else set()
    for m in ades:
        if m in lab23[d]: continue
        y=1 if (d,m) in pos else (np.nan if m in lab24.get(d,set()) else 0)
        if np.isnan(y): continue
        A,B,C,Dd=offd.get((d,m),(0,0,0,0))
        rows.append((d,m,y,A,B,C,Dd,len(s4),sum(m in lab23[s] for s in s4),len(s3),sum(m in lab23[s] for s in s3),len(sg),sum(m in lab23[s] for s in sg),cnt[m]))
T=pd.DataFrame(rows,columns=['ing','ade','y','A','B','C','D','n4','k4','n3','k3','ng','kg','base_k']); T['base_n']=N
T['atc2']=T.ing.map(lambda d: sorted(atc[d])[0][:3])
T.to_parquet(D+'pvnal_pairs.parquet'); print(T.shape, T.y.sum(), T.y.mean())
json.dump(dict(s4={d:sorted(set().union(*[by4[c] for c in atc[d]])-{d}) for d in risk}, s3={d:sorted(set().union(*[by3[c[:4]] for c in atc[d]])-{d}) for d in risk},
  sg={d:(sorted(set().union(*[byg[g] for g in dtg[d]])-{d}) if dtg[d] else []) for d in risk}, lab23={d:sorted(map(int,v)) for d,v in lab23.items()}, dtg={d:sorted(v) for d,v in dtg.items()}, atc=atc),open(D+'pvnal_aux.json','w'))
