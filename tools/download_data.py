# ogbl-collab (needed by D1 and D2) is fetched by scripts/fetch_benchmarks.py.
"""Download every public dataset the graph locks need into $AMETHYST_DATA (default ./data). Nothing large is committed.
usage: python tools/download_data.py [tdc] [admet] [ddi] [biokg]   (no args = all)
Sources (all public): PyTDC (https://tdcommons.ai; HuRI, TWOSIDES, DrugBank DDI, DisGeNET, miRTarBase);
OGB ogbl-ddi and ogbl-biokg official splits (https://snap.stanford.edu/ogb/data/linkproppred/{ddi,biokg}.zip).
The ogb package's own downloader uses an http:// URL that currently returns HTTP 500, so the zips are fetched over https."""
import os, sys, zipfile, urllib.request, shutil
import numpy as np
want = set(sys.argv[1:]) or {'tdc', 'ddi', 'biokg', 'admet'}
if not want <= {'tdc', 'ddi', 'biokg', 'admet'}: sys.exit(__doc__)
DATA = os.environ.get('AMETHYST_DATA', 'data'); os.makedirs(DATA, exist_ok=True)
def fetch(url, dst):
    if os.path.exists(dst): return
    print('downloading', url, flush=True); tmp = dst + '.part'
    with urllib.request.urlopen(url) as r, open(tmp, 'wb') as f: shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dst)
if 'tdc' in want:
    from tdc.multi_pred import PPI, DDI, GDA, MTI
    P = f'{DATA}/tdc'
    PPI(name='HuRI', path=P); DDI(name='TWOSIDES', path=P); DDI(name='DrugBank', path=P); GDA(name='DisGeNET', path=P); MTI(name='miRTarBase', path=P)
    print('tdc ok', sorted(os.listdir(P)), flush=True)
if 'admet' in want:
    from tdc.benchmark_group import admet_group
    admet_group(path=f'{DATA}/tdc'); print('admet ok', flush=True)
if 'ddi' in want:
    import torch
    z = f'{DATA}/ddi.zip'; fetch('https://snap.stanford.edu/ogb/data/linkproppred/ddi.zip', z)
    with zipfile.ZipFile(z) as Z: Z.extractall(DATA)
    T = f'{DATA}/ddi/split/target'; tr, va, te = (torch.load(f'{T}/{s}.pt', weights_only=False) for s in ['train', 'valid', 'test'])
    np.savez(f'{DATA}/ddi_split.npz', train=np.asarray(tr['edge']), valid=np.asarray(va['edge']), valid_neg=np.asarray(va['edge_neg']),
             test=np.asarray(te['edge']), test_neg=np.asarray(te['edge_neg']))
    print('ddi ok', flush=True)
if 'biokg' in want:
    z = f'{DATA}/biokg.zip'; fetch('https://snap.stanford.edu/ogb/data/linkproppred/biokg.zip', z)
    with zipfile.ZipFile(z) as Z: Z.extractall(DATA)
    assert os.path.exists(f'{DATA}/biokg/split/random/train.pt'); print('biokg ok', flush=True)
