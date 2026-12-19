# ruff: noqa: E401, E501, E701, E702, E741, I001
"""Fetch current ATC codes per RxCUI from the NLM RxClass API into <data_root>/pvnal/atc.json.

Reads the ingredients of the single-ingredient labels in <data_root>/pvnal/20230309/. Sends only RxCUIs.
Failed requests are not cached, so a rerun retries them, and the exit status is 1 while any remain.
RxClass reports current membership, so a later run can differ from the archived codes. See docs/faers-kb.md.
Usage: python pvnal_atc.py [data_root]   (default: data)"""
import pandas as pd, requests, json, os, sys, concurrent.futures as cf, time

def get(rx):
    for _ in range(3):
        try:
            r=requests.get('https://rxnav.nlm.nih.gov/REST/rxclass/class/byRxcui.json',params={'rxcui':rx,'relaSource':'ATC'},timeout=30).json()
            l=r.get('rxclassDrugInfoList',{}).get('rxclassDrugInfo',[])
            return sorted({x['rxclassMinConceptItem']['classId'] for x in l})
        except Exception: time.sleep(2)
    return None

def main():
    D=(sys.argv[1] if len(sys.argv)>1 else 'data').rstrip('/')+'/pvnal/'; out=D+'atc.json'
    a=pd.read_csv(D+'20230309/adverse_reactions_active_labels.csv.gz',usecols=['num_ingredients','ingredients_rxcuis','ingredients_names'])
    a=a[a.num_ingredients==1].drop_duplicates('ingredients_rxcuis')
    res={}
    if os.path.exists(out):
        with open(out) as f: res={k:v for k,v in json.load(f).items() if v is not None}
    todo=[str(x) for x in a.ingredients_rxcuis if str(x) not in res]
    with cf.ThreadPoolExecutor(6) as ex:
        for rx,v in zip(todo, ex.map(get,todo)):
            if v is not None: res[rx]=v
    with open(out,'w') as f: json.dump(res,f)
    failed=sum(1 for x in todo if x not in res)
    print(len(res), sum(1 for v in res.values() if v), 'failed', failed)
    return 1 if failed else 0

if __name__=='__main__': sys.exit(main())
