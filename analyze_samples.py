import os, re, random

BASE = r'd:\DeepMID-main\白茶FID-大创'

VARIETY_MAP = {'银针': 'YZ', '牡丹': 'MD', '寿眉': 'SM'}
ORIGIN_MAP = {'天湖': 'TH', '广福': 'GF', '大延': 'DY'}
PROVINCE_MAP = {'福州': 'FZ', '福鼎': 'FD'}

def parse_named_sample(name):
    parts = name.split(' - ')
    if len(parts) < 5:
        return None
    seq = parts[1].strip()
    variety_info = parts[2].strip()
    province = parts[3].strip()
    solvent_raw = parts[4].strip()
    repeat = parts[5].strip() if len(parts) >= 6 else '1'

    variety = origin = year = None
    for v in ['银针', '牡丹', '寿眉']:
        if v in variety_info: variety = v
    for o in ['天湖', '广福', '大延']:
        if o in variety_info: origin = o
    ym = re.search(r'(\d+)\s*年', variety_info)
    if ym: year = ym.group(1)
    if not all([variety, origin, year]): return None

    solvent = 'DMSO' if 'dmso' in solvent_raw.lower() else ('D2O' if '重水' in solvent_raw or 'd2o' in solvent_raw.lower() else None)
    if not solvent and 'noesygppr1d' in seq.lower(): solvent = 'D2O'

    return {'variety': variety, 'origin': origin, 'year': year, 'province': province, 'solvent': solvent, 'repeat': repeat, 'seq': seq}

def read_acqus(sample_path):
    acqus_path = os.path.join(sample_path, 'acqus')
    if not os.path.exists(acqus_path): return None, None
    with open(acqus_path, 'r') as f:
        content = f.read()
    pulprog = solvent = None
    for line in content.split('\n'):
        if 'PULPROG' in line and '<' in line:
            pulprog = line.split('<')[1].split('>')[0]
        if 'SOLVENT' in line and '<' in line:
            solvent = line.split('<')[1].split('>')[0]
    return pulprog, solvent

# Excel metadata mapping
excel_batch1 = [
    "福鼎库大延白毫银针1年","福鼎库大延白毫银针3年","福鼎库大延白毫银针7年",
    "福鼎库大延白牡丹1年","福鼎库大延白牡丹3年","福鼎库大延白牡丹7年",
    "福鼎库大延寿眉1年","福鼎库大延寿眉3年","福鼎库大延寿眉7年",
    "福州库大延白毫银针1年","福州库大延白毫银针3年","福州库大延白毫银针7年",
    "福州库大延白牡丹1年","福州库大延白牡丹3年","福州库大延白牡丹7年",
    "福州库大延寿眉1年","福州库大延寿眉3年","福州库大延寿眉7年",
    "福鼎库天湖白毫银针1年","福鼎库天湖白毫银针3年","福鼎库天湖白毫银针7年",
    "福鼎库天湖白牡丹1年","福鼎库天湖白牡丹3年","福鼎库天湖白牡丹7年",
    "福鼎库天湖寿眉1年","福鼎库天湖寿眉3年","福鼎库天湖寿眉7年",
    "福州库天湖白毫银针1年","福州库天湖白毫银针3年","福州库天湖白毫银针7年",
    "福州库天湖白牡丹1年","福州库天湖白牡丹3年","福州库天湖白牡丹7年",
    "福州库天湖寿眉1年","福州库天湖寿眉3年","福州库天湖寿眉7年",
]

excel_batch2 = [
    "福鼎库广福白毫银针1年","福鼎库广福白毫银针3年","福鼎库广福白毫银针7年",
    "福鼎库广福白牡丹1年","福鼎库广福白牡丹3年","福鼎库广福白牡丹7年",
    "福鼎库广福寿眉1年","福鼎库广福寿眉3年","福鼎库广福寿眉7年",
    "福州库广福白毫银针1年","福州库广福白毫银针3年","福州库广福白毫银针7年",
    "福州库广福白牡丹1年","福州库广福白牡丹3年","福州库广福白牡丹7年",
    "福州库广福寿眉1年","福州库广福寿眉3年","福州库广福寿眉7年",
]

def parse_excel_name(name):
    province = origin = variety = year = None
    for p in ['福鼎', '福州']:
        if p in name: province = p
    for o in ['大延', '天湖', '广福']:
        if o in name: origin = o
    for v in ['白毫银针', '银针', '白牡丹', '牡丹', '寿眉']:
        if v in name:
            variety = '银针' if '银针' in v else ('牡丹' if '牡丹' in v else '寿眉')
    ym = re.search(r'(\d+)\s*年', name)
    if ym: year = ym.group(1)
    return province, origin, variety, year

# Process all samples
all_samples = []
for date_dir in sorted(os.listdir(BASE)):
    date_path = os.path.join(BASE, date_dir)
    if not os.path.isdir(date_path): continue
    for sample_name in os.listdir(date_path):
        sample_path = os.path.join(date_path, sample_name)
        if not os.path.isdir(sample_path): continue
        if sample_name.endswith('.mnova') or sample_name.startswith('~$'): continue
        if not os.path.exists(os.path.join(sample_path, 'pdata')): continue
        if not os.path.exists(os.path.join(sample_path, 'acqus')): continue

        parsed = parse_named_sample(sample_name)

        if parsed is None:
            pulprog, solvent_raw = read_acqus(sample_path)
            exp_num = sample_name.strip()
            idx = int(exp_num) - 1 if exp_num.isdigit() else -1
            if date_dir == '20220701' and 0 <= idx < len(excel_batch1):
                prov, orig, var, yr = parse_excel_name(excel_batch1[idx])
                parsed = {'variety': var, 'origin': orig, 'year': yr, 'province': prov,
                          'solvent': 'DMSO' if solvent_raw and 'DMSO' in solvent_raw.upper() else 'D2O',
                          'repeat': '1', 'seq': pulprog or 'unknown', 'from_excel': True}
            elif date_dir.startswith('20220708') and 0 <= idx < len(excel_batch2):
                prov, orig, var, yr = parse_excel_name(excel_batch2[idx])
                parsed = {'variety': var, 'origin': orig, 'year': yr, 'province': prov,
                          'solvent': 'DMSO' if solvent_raw and 'DMSO' in solvent_raw.upper() else 'D2O',
                          'repeat': '1', 'seq': pulprog or 'unknown', 'from_excel': True}
            else:
                sol = 'DMSO' if solvent_raw and 'DMSO' in solvent_raw.upper() else ('D2O' if solvent_raw else 'Unknown')
                parsed = {'variety': None, 'origin': None, 'year': None, 'province': None,
                          'solvent': sol, 'repeat': '1', 'seq': pulprog or 'unknown', 'unmapped': True}

        parsed['date_dir'] = date_dir
        parsed['original_name'] = sample_name
        parsed['original_path'] = os.path.join(date_dir, sample_name)
        all_samples.append(parsed)

def make_target_name(s):
    v = VARIETY_MAP.get(s.get('variety'), 'XX')
    o = ORIGIN_MAP.get(s.get('origin'), 'XX')
    y = f"{s['year']}Y" if s.get('year') else 'XY'
    p = PROVINCE_MAP.get(s.get('province'), 'XX')
    sol = s.get('solvent', 'XX')
    rep = s.get('repeat', '1')
    seq = s.get('seq', 'unknown')
    return f"{v}_{o}_{y}_{p}_{sol}_{seq}_rep{rep}"

for s in all_samples:
    s['target_name'] = make_target_name(s)

out = []
out.append("=" * 80)
out.append("DEEPMID NMR DATA REORGANIZATION - ANALYSIS REPORT")
out.append("=" * 80)
out.append("")

out.append(f"Total valid NMR samples: {len(all_samples)}")
mapped_named = sum(1 for s in all_samples if s.get('variety') and not s.get('from_excel'))
mapped_excel = sum(1 for s in all_samples if s.get('from_excel'))
unmapped_count = sum(1 for s in all_samples if s.get('unmapped'))
out.append(f"  - Named (parsed from directory name): {mapped_named}")
out.append(f"  - Mapped via Excel metadata: {mapped_excel}")
out.append(f"  - Unmapped (generic name): {unmapped_count}")
out.append("")

dmso = [s for s in all_samples if s['solvent'] == 'DMSO']
d2o = [s for s in all_samples if s['solvent'] == 'D2O']
other = [s for s in all_samples if s['solvent'] not in ['DMSO', 'D2O']]
out.append(f"Solvent distribution:")
out.append(f"  DMSO: {len(dmso)} samples")
out.append(f"  D2O:  {len(d2o)} samples")
if other:
    out.append(f"  Other/Unknown: {len(other)} samples")
out.append("")

mapped = [s for s in all_samples if s.get('variety')]
out.append("Variety distribution (mapped samples only):")
for v in ['银针', '牡丹', '寿眉']:
    cnt = sum(1 for s in mapped if s['variety'] == v)
    out.append(f"  {v} ({VARIETY_MAP[v]}): {cnt}")
out.append("")

out.append("Origin distribution (mapped samples only):")
for o in ['天湖', '广福', '大延']:
    cnt = sum(1 for s in mapped if s['origin'] == o)
    out.append(f"  {o} ({ORIGIN_MAP[o]}): {cnt}")
out.append("")

out.append("Year distribution (mapped samples only):")
for y in ['1', '3', '7']:
    cnt = sum(1 for s in mapped if s['year'] == y)
    out.append(f"  {y}年: {cnt}")
out.append("")

out.append("Province distribution (mapped samples only):")
for p in ['福州', '福鼎']:
    cnt = sum(1 for s in mapped if s['province'] == p)
    out.append(f"  {p} ({PROVINCE_MAP[p]}): {cnt}")
out.append("")

out.append("Pulse sequences:")
seqs = {}
for s in all_samples:
    sq = s.get('seq', 'unknown')
    seqs[sq] = seqs.get(sq, 0) + 1
for sq, cnt in sorted(seqs.items(), key=lambda x: -x[1]):
    out.append(f"  {sq}: {cnt}")
out.append("")

out.append("=" * 80)
out.append("TARGET DIRECTORY TREE")
out.append("=" * 80)
out.append("")
out.append("Design rationale (from DeepMID.py source code analysis):")
out.append("  - read_bruker_hs_base() uses os.listdir(data_folder) -> flat directory")
out.append("  - Each subfolder name becomes sample['name']")
out.append("  - Model loads pickle files from aug/ for training labels")
out.append("  - Target: two flat directories organized by solvent,")
out.append("    with standardized encoded sample names")
out.append("")
out.append("data/white_tea/")
out.append("")

# Manual tree
tree = {}
for s in all_samples:
    sol = s['solvent'] if s['solvent'] in ['DMSO', 'D2O'] else 'Unknown'
    v = VARIETY_MAP.get(s.get('variety'), 'XX')
    o = ORIGIN_MAP.get(s.get('origin'), 'XX')
    y = f"{s['year']}Y" if s.get('year') else 'XY'
    key = (sol, v, o, y)
    tree[key] = tree.get(key, 0) + 1

# Build tree string manually
tree_str = []
tree_str.append("data/white_tea/")
tree_str.append("|")
for sol in sorted(set(k[0] for k in tree.keys())):
    tree_str.append(f"├── {sol}/")
    for v in sorted(set(k[1] for k in tree.keys() if k[0] == sol)):
        v_count = sum(cnt for k, cnt in tree.items() if k[0] == sol and k[1] == v)
        is_last_v = v == sorted(set(k[1] for k in tree.keys() if k[0] == sol))[-1]
        prefix_v = "└──" if is_last_v else "├──"
        tree_str.append(f"│   {prefix_v} {v}/ ({v_count} samples)")
        for o in sorted(set(k[2] for k in tree.keys() if k[0] == sol and k[1] == v)):
            o_count = sum(cnt for k, cnt in tree.items() if k[0] == sol and k[1] == v and k[2] == o)
            is_last_o = o == sorted(set(k[2] for k in tree.keys() if k[0] == sol and k[1] == v))[-1]
            prefix_o = "└──" if is_last_o else "├──"
            tree_str.append(f"│   │   {prefix_o} {o}/ ({o_count} samples)")
            for y in sorted(set(k[3] for k in tree.keys() if k[0] == sol and k[1] == v and k[2] == o)):
                y_count = sum(cnt for k, cnt in tree.items() if k[0] == sol and k[1] == v and k[2] == o and k[3] == y)
                is_last_y = y == sorted(set(k[3] for k in tree.keys() if k[0] == sol and k[1] == v and k[2] == o))[-1]
                prefix_y = "└──" if is_last_y else "├──"
                tree_str.append(f"│   │   │   {prefix_y} {y}/ ({y_count} samples)")
    tree_str.append("│")

for line in tree_str:
    out.append(line)
out.append("")

out.append("Leaf naming convention: {V}_{O}_{Y}_{P}_{Solvent}_{Seq}_rep{R}")
out.append("  V = Variety (YZ=银针, MD=牡丹, SM=寿眉)")
out.append("  O = Origin (TH=天湖, GF=广福, DY=大延)")
out.append("  Y = Year (1Y, 3Y, 7Y)")
out.append("  P = Province (FZ=福州, FD=福鼎)")
out.append("  Seq = Pulse sequence (noesy1d, noesyppr1d, etc.)")
out.append("  R = Replicate number")
out.append("Example: YZ_TH_1Y_FD_DMSO_noesy1d_rep1")
out.append("")

out.append("=" * 80)
out.append("MAPPING LIST (random 15 samples)")
out.append("=" * 80)
out.append("")

random.seed(42)
sample_pool = all_samples[:]
random.shuffle(sample_pool)
for s in sample_pool[:15]:
    out.append(f"  Original: {s['original_path']}")
    out.append(f"    -> Metadata: variety={s.get('variety')}, origin={s.get('origin')}, year={s.get('year')}, province={s.get('province')}, solvent={s['solvent']}, repeat={s.get('repeat')}, seq={s.get('seq')}")
    out.append(f"    -> Target:   data/white_tea/{s['solvent']}/{s['target_name']}/")
    out.append("")

if unmapped_count > 0:
    out.append("=" * 80)
    out.append(f"UNMAPPED SAMPLES ({unmapped_count}) - NEED MANUAL REVIEW")
    out.append("=" * 80)
    out.append("")
    for s in all_samples:
        if s.get('unmapped'):
            out.append(f"  {s['original_path']}: seq={s.get('seq')}, solvent={s['solvent']}")

with open(r'd:\DeepMID-main\reorganization_report.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(out))
print("Report written to reorganization_report.txt")
