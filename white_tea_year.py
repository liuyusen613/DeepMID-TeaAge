# -*- coding: utf-8 -*-
"""
White Tea NMR Year Classification
- Strict solvent separation: D2O and DMSO groups modeled independently
- Year-aware augmentation: pos=same year, neg=different year
- Flat Bruker format: sample_dir/pdata/1  (no intermediate '1/' wrapper)
"""
import os, re, pickle, random, sys
from collections import defaultdict, Counter

import numpy as np
from sklearn.utils import shuffle
from tqdm import tqdm

from airPLS import airPLS
import nmrglue as ng

# ---------------------------------------------------------------------------
# 1. Flat Bruker reader for white tea data_processed layout
# ---------------------------------------------------------------------------
def read_bruker_flat(nmr_path, bRaw=False, bMinMaxScale=False):
    """Read a single flat Bruker directory: {nmr_path}/pdata/1"""
    nmr_path = os.path.normpath(nmr_path)
    if bRaw:
        dic, fid = ng.fileio.bruker.read(nmr_path)
        zero_fill_size = dic['acqus']['TD']
        fid = ng.bruker.remove_digital_filter(dic, fid)
        fid = ng.proc_base.zf_size(fid, zero_fill_size)
        fid = ng.proc_base.fft(fid)
    else:
        dic, fid = ng.fileio.bruker.read_pdata(os.path.join(nmr_path, 'pdata', '1'))
        zero_fill_size = dic['acqus']['TD']
        offset = (float(dic['acqus']['SW'])/2) - (float(dic['acqus']['O1'])/float(dic['acqus']['BF1']))
        start = float(dic['acqus']['SW']) - offset
        end = -offset
        step = float(dic['acqus']['SW']) / zero_fill_size
        ppms = np.arange(start, end, -step)[:zero_fill_size]

        # baseline correction
        baseline = airPLS(fid, lambda_=100, porder=1, itermax=15)
        fid = fid - baseline

        # zero out common solvent peaks
        solvent_zones = [(5.365,5.100), (4.160,3.800), (1.060,1.030),
                         (1.180,1.105), (3.530,3.190)]
        for lo, hi in solvent_zones:
            try:
                a = np.min(np.where(np.round(ppms, 3) == lo))
                b = np.min(np.where(np.round(ppms, 3) == hi))
                fid[a:b] = 0
            except ValueError:
                pass

    if bMinMaxScale:
        fid = fid / (np.max(fid) + 1e-12)

    # trim to 10.7..0.3 ppm region (32724 points)
    try:
        v = np.max(np.where(np.round(ppms, 3) == 10.700))
    except ValueError:
        v = 0
    b = v + 32724
    return {'name': nmr_path.split(os.sep)[-1],
            'ppm': ppms[v:b], 'fid': fid[v:b], 'bRaw': bRaw}


def read_bruker_flat_dir(data_folder):
    """Read all flat Bruker samples from a directory, skip 2D/malformed ones."""
    spectra = []
    skipped = 0
    items = [d for d in os.listdir(data_folder)
             if os.path.isdir(os.path.join(data_folder, d))]
    for name in tqdm(items, desc=data_folder.split(os.sep)[-1]):
        nmr_path = os.path.join(data_folder, name)
        try:
            s = read_bruker_flat(nmr_path, False, True)
            if s['fid'].shape[0] < 100:
                skipped += 1
                continue
            spectra.append(s)
        except Exception:
            skipped += 1
    if skipped:
        print(f'  Skipped {skipped} unreadable/2D samples')
    return spectra


# ---------------------------------------------------------------------------
# 2. Filename parser
# ---------------------------------------------------------------------------
_PAT = re.compile(
    r'^(?P<proc>[A-Z]{2})_(?P<tea>[A-Z]{2})_(?P<year>\d+Y)_'
    r'(?P<part>[A-Z]{2})_(?P<solvent>D2O|DMSO)_'
    r'(?P<seq>[a-zA-Z0-9]+)_rep(?P<rep>\d+)')

def parse_name(name):
    m = _PAT.match(name)
    return m.groupdict() if m else None


# ---------------------------------------------------------------------------
# 3. Statistics
# ---------------------------------------------------------------------------
def print_stats(buckets, year_index):
    print('\n' + '='*65)
    print('  White Tea NMR Sample Statistics by Solvent / Year')
    print('='*65)
    print(f'{"Solvent":<8} {"Year":<6} {"#Samples":<10} {"Processings":<30}')
    print('-'*65)
    for sol in ['D2O', 'DMSO']:
        yi = year_index[sol]
        for yr in sorted(yi):
            samples = yi[yr]
            pc = Counter(s['meta']['proc'] for s in samples)
            tc = Counter(s['meta']['tea'] for s in samples)
            pt = Counter(s['meta']['part'] for s in samples)
            detail = f"proc:{dict(pc)} tea:{dict(tc)} part:{dict(pt)}"
            print(f'{sol:<8} {yr:<6} {len(samples):<10} {detail:<30}')
        print(f'  -> {sol} subtotal: {len(buckets[sol])}')
    print('-'*65)
    for sol in ['D2O', 'DMSO']:
        yi = year_index[sol]
        counts = {y: len(v) for y, v in yi.items()}
        if counts:
            mx, mn = max(counts.values()), min(counts.values())
            ratio = mx/mn
            flag = 'OK' if ratio < 2 else ('MILD' if ratio < 3 else 'WARN')
            print(f'  [{sol}] {counts}  max/min={ratio:.2f} ({flag})')
    print('='*65)


# ---------------------------------------------------------------------------
# 4. Year-aware augmentation
# ---------------------------------------------------------------------------
def _mix(pool, ids, low=0.2, high=1.0):
    """Weighted mix of spectra from pool at given indices, with chem-shift jitter."""
    base = pool[ids[-1]]['fid']
    no = random.randint(0, len(ids)-1)
    ratio = random.uniform(low, high)
    x = ratio * base
    x = np.roll(x, random.randint(-20, 20))
    for j in range(no):
        s = ratio * pool[ids[j]]['fid']
        x = x + np.roll(s, random.randint(-20, 20))
    return x


def year_augment(spectra, year_index, n, max_mix=3, noise=0.0001):
    """
    Year-aware augmentation within ONE solvent group.
    pos (y=1): R and S from the SAME year
    neg (y=0): R from year_A, S from year_B (A != B)
    Returns {'R':..., 'S':..., 'y':...}
    """
    years = sorted(year_index.keys())
    if len(years) < 2:
        raise ValueError(f'Need >=2 years, got {len(years)}')

    p = spectra[0]['ppm'].shape[0]
    Rp = np.zeros((n, p), dtype=np.float32)
    Sp = np.zeros((n, p), dtype=np.float32)
    Rn = np.zeros((n, p), dtype=np.float32)
    Sn = np.zeros((n, p), dtype=np.float32)

    for i in tqdm(range(n), desc='Augment'):
        n1, n2, n3, n4 = [np.random.normal(0, 1, p) for _ in range(4)]

        # --- positive: same year ---
        pos_yr = random.choice(years)
        pos_pool = year_index[pos_yr]
        k = min(max_mix+1, len(pos_pool))
        ids = random.sample(range(len(pos_pool)), k)
        Rp[i] = pos_pool[ids[-1]]['fid'] + (n1 - n1.min()) * noise
        Sp[i] = _mix(pos_pool, ids) + (n2 - n2.min()) * noise

        # --- negative: different years ---
        other_yrs = [y for y in years if y != pos_yr]
        neg_yr = random.choice(other_yrs)
        neg_pool = year_index[neg_yr]
        Rn[i] = pos_pool[random.randrange(len(pos_pool))]['fid'] + (n3 - n3.min()) * noise
        k2 = min(max_mix+1, len(neg_pool))
        ids2 = random.sample(range(len(neg_pool)), k2)
        Sn[i] = _mix(neg_pool, ids2) + (n4 - n4.min()) * noise

    R = np.vstack((Rp, Rn))
    S = np.vstack((Sp, Sn))
    y = np.concatenate([np.ones(n, dtype=np.float32),
                         np.zeros(n, dtype=np.float32)])
    # Memory-safe shuffle (avoids sklearn copy overhead)
    idx = np.random.permutation(len(y))
    return {'R': R[idx], 'S': S[idx], 'y': y[idx]}


# ---------------------------------------------------------------------------
# 5. Main
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    ROOT = 'data_processed'
    print('='*50)
    print('White Tea NMR: Year Classification Data Prep')
    print('='*50)

    # Load and parse
    buckets = {'D2O': [], 'DMSO': []}
    excluded = []

    for folder, sol in [('D2O_FLAT', 'D2O'), ('DMSO_FLAT', 'DMSO')]:
        path = os.path.join(ROOT, folder)
        if not os.path.isdir(path):
            continue
        spectra = read_bruker_flat_dir(path)
        print(f'  Loaded {sol}: {len(spectra)} readable 1D spectra')
        for s in spectra:
            meta = parse_name(s['name'])
            if meta is None:
                excluded.append(s['name'])
                continue
            s['meta'] = meta
            s['solvent'] = sol
            buckets[sol].append(s)

    # Build year index
    year_index = {}
    for sol in ['D2O', 'DMSO']:
        year_index[sol] = defaultdict(list)
        for s in buckets[sol]:
            year_index[sol][s['meta']['year']].append(s)

    # Print stats
    print_stats(buckets, year_index)
    print(f'  Excluded (XX_XX method/no-year): {len(excluded)}')

    # Generate augmented data (memory-safe: smaller n to fit ~16GB RAM)
    os.makedirs('aug', exist_ok=True)
    for sol in ['D2O', 'DMSO']:
        yi = year_index[sol]
        if len(yi) < 2:
            print(f'  SKIP {sol}: only {len(yi)} year(s)')
            continue

        print(f'\n--- {sol}: generating train/valid/test ---')
        # Use smaller n: each pos/neg array is n x 32724 x 4 bytes
        # n=5000 -> ~0.65 GB per chunk, vstack ~1.3 GB, total safe for 16 GB RAM
        aug_train = year_augment(buckets[sol], yi, 5000, max_mix=3)
        aug_valid = year_augment(buckets[sol], yi, 1000, max_mix=3)
        aug_test  = year_augment(buckets[sol], yi, 1000, max_mix=3)

        for tag, data in [('train', aug_train), ('valid', aug_valid), ('test', aug_test)]:
            fname = f'aug/white_tea_{sol}_{tag}.pkl'
            with open(fname, 'wb') as f:
                pickle.dump(data, f, protocol=4)
            n_pos = int(np.sum(data['y']))
            print(f'  {tag}: R={data["R"].shape} S={data["S"].shape} '
                  f'pos={n_pos} neg={len(data["y"])-n_pos} -> {fname}')

    print('\nDone.')
