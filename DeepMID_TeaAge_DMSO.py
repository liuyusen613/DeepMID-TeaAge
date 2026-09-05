# -*- coding: utf-8 -*-
"""
DeepMID_TeaAge.py — 白茶年份鉴别 自包含实时训练脚本
======================================================
- 直接扫描 data_processed/DMSO_FLAT/，不依赖任何 .pkl 文件
- On-the-fly 数据增强：线性叠加 + 化学位移偏移 + 噪声注入
- 年份感知配对：pos=同年混合, neg=跨年混合
- tf.data.Dataset 生成器模式，batch-by-batch 内存安全
- 仅使用 DMSO_FLAT，严禁混入 D2O
"""
import os, re, random, sys
from collections import defaultdict, Counter

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

# ---- TensorFlow 环境 (必须在 import tensorflow 之前) ----
os.environ['KMP_DUPLICATE_LIB_OK'] = 'True'
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '0'

import tensorflow as tf
import tensorflow.keras.backend as K
from tensorflow.keras import Input, layers, models
from tensorflow.keras.layers import Layer
from tensorflow.keras.optimizers import Adam

# 显存动态增长 — RTX 3050 Ti 4GB 安全策略
gpus = tf.config.experimental.list_physical_devices('GPU')
if gpus:
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)
    print(f'[GPU] {len(gpus)} device(s), memory_growth=True')
else:
    print('[GPU] None found, using CPU')

# ---- NMR 读取依赖 ----
from airPLS import airPLS
import nmrglue as ng

# ===================================================================
# Part 1: 扁平化 Bruker 读取器 (自包含，无外部依赖)
# ===================================================================
def read_one_bruker_flat(nmr_path):
    """读取单个白茶 Bruker 目录: {nmr_path}/pdata/1"""
    nmr_path = os.path.normpath(nmr_path)
    dic, fid = ng.fileio.bruker.read_pdata(os.path.join(nmr_path, 'pdata', '1'))
    zero_fill_size = dic['acqus']['TD']
    offset = (float(dic['acqus']['SW'])/2) - (float(dic['acqus']['O1'])/float(dic['acqus']['BF1']))
    start = float(dic['acqus']['SW']) - offset
    end = -offset
    step = float(dic['acqus']['SW']) / zero_fill_size
    ppms = np.arange(start, end, -step)[:zero_fill_size]

    # airPLS 基线校正
    baseline = airPLS(fid, lambda_=100, porder=1, itermax=15)
    fid = fid - baseline

    # 溶剂峰归零
    for lo, hi in [(5.365,5.100),(4.160,3.800),(1.060,1.030),(1.180,1.105),(3.530,3.190)]:
        try:
            a = np.min(np.where(np.round(ppms,3)==lo))
            b = np.min(np.where(np.round(ppms,3)==hi))
            fid[a:b] = 0
        except ValueError:
            pass

    # MinMax 归一化
    fid = fid / (np.max(fid) + 1e-12)

    # 截取 10.7~0.3 ppm
    try:
        v = np.max(np.where(np.round(ppms,3)==10.700))
    except ValueError:
        v = 0
    b = v + 32724
    return {'name': nmr_path.split(os.sep)[-1], 'ppm': ppms[v:b], 'fid': fid[v:b]}


# ===================================================================
# Part 2: 文件名解析 & 数据加载
# ===================================================================
# 白茶命名规范:
#   {GRADE}_{BRAND}_{YEAR}_{LOCATION}_{SOLVENT}_{SEQUENCE}_rep{REP}[_EXTRA]
#   GRADE:   YZ=银针(YinZhen),  MD=牡丹(MuDan),  SM=寿眉(ShouMei)
#   BRAND:   DY=大延(DaYan),    GF=广福(GuangFu), TH=天湖(TianHu)
#   YEAR:    1Y / 3Y / 7Y
#   LOCATION:FD=福鼎(FuDing),   FZ=福州(FuZhou)
#   SOLVENT: D2O / DMSO (注: 文件名中用 _D2O_ 或 _DMSO_ 标识)
#   SEQUENCE:noesy1d, noesyppr1d, noesygppr1d, zgpr, zg30 等
_NAME_RE = re.compile(
    r'^(?P<grade>[A-Z]{2})_(?P<brand>[A-Z]{2})_(?P<year>\d+Y)_'
    r'(?P<location>[A-Z]{2})_(?P<solvent>D2O|DMSO)_'
    r'(?P<seq>[a-zA-Z0-9]+)_rep(?P<rep>\d+)')

# 溶剂判定增强逻辑
def detect_solvent(name):
    """
    多层溶剂检测:
      1) 若文件名包含 'dmso' (不区分大小写) → DMSO
      2) 若序列为 noesygppr1d → 强制 D2O (这是 D2O 专用水峰压制序列)
      3) 否则从 regex 中提取溶剂字段
    """
    name_lower = name.lower()
    if 'dmso' in name_lower:
        return 'DMSO'
    if 'noesygppr1d' in name_lower:
        return 'D2O'
    m = _NAME_RE.match(name)
    if m:
        return m.group('solvent')
    return 'UNKNOWN'

# 等级/品牌中文映射
_GRADE_CN = {'YZ': '银针', 'MD': '牡丹', 'SM': '寿眉'}
_BRAND_CN = {'DY': '大延', 'GF': '广福', 'TH': '天湖'}
_LOC_CN   = {'FD': '福鼎', 'FZ': '福州'}

def parse_filename(name):
    """解析白茶文件名, 返回 meta dict (含中文名) 或 None"""
    m = _NAME_RE.match(name)
    if m is None:
        return None
    d = m.groupdict()
    d['solvent'] = detect_solvent(name)  # 覆写溶剂 (增强判定)
    d['grade_cn'] = _GRADE_CN.get(d['grade'], d['grade'])
    d['brand_cn'] = _BRAND_CN.get(d['brand'], d['brand'])
    d['loc_cn']   = _LOC_CN.get(d['location'], d['location'])
    return d


def load_d2o_spectra(data_dir='data_processed/DMSO_FLAT', allowed_dirs=None):
    """加载 D2O 1D NMR 光谱，按年份分组。
    若 allowed_dirs 非空，则仅加载白名单中的子目录（用于物理隔离训练/盲测集）。"""
    year_pool = defaultdict(list)
    skipped = 0
    allowed = set(allowed_dirs) if allowed_dirs is not None else None

    items = sorted(os.listdir(data_dir))
    for name in tqdm(items, desc='Loading DMSO spectra'):
        full = os.path.join(data_dir, name)
        if not os.path.isdir(full):
            continue
        # 物理隔离检查
        if allowed is not None and name not in allowed:
            skipped += 1
            continue
        meta = parse_filename(name)
        if meta is None:
            skipped += 1
            continue
        if meta['solvent'] != 'DMSO':
            skipped += 1
            continue
        try:
            s = read_one_bruker_flat(full)
            if s['fid'].shape[0] < 100:
                skipped += 1
                continue
            s['meta'] = meta
            s['year'] = meta['year']
            year_pool[meta['year']].append(s)
        except Exception:
            skipped += 1

    print(f'[Load] Loaded {sum(len(v) for v in year_pool.values())} spectra, '
          f'skipped={skipped}')
    for yr in sorted(year_pool):
        pool = year_pool[yr]
        grade_cnt = Counter(s['meta']['grade'] for s in pool)
        brand_cnt = Counter(s['meta']['brand'] for s in pool)
        print(f'  {yr}: {len(pool)} samples  '
              f'grade={dict(grade_cnt)}  brand={dict(brand_cnt)}')
    return dict(year_pool)


# ===================================================================
# Part 3: On-the-fly 数据增强生成器 (tf.data.Dataset)
# ===================================================================
def _augment_mix(pool, idx_list):
    """从 pool 中选取 idx_list 指定的光谱进行随机加权混合 + 化学位移偏移"""
    no = random.randint(0, len(idx_list)-1)
    ratio = random.uniform(0.2, 1.0)
    x = ratio * pool[idx_list[-1]]['fid'].copy()
    x = np.roll(x, random.randint(-20, 20))
    for j in range(no):
        r = random.uniform(0.2, 1.0)
        s = r * pool[idx_list[j]]['fid']
        x = x + np.roll(s, random.randint(-20, 20))
    return x.astype(np.float32)


def year_pair_generator(year_pool, batch_size=8):
    """
    无限生成器: 每次 yield (R_batch, S_batch, y_batch)
    - pos (1): R 和 S 来自同一年份+同等级的不同样本。80%概率进行2-4样本线性混合，
               20%概率不做混合（仅噪声+位移，同年锚点）。
    - neg (0): R 来自年份 A, S 来自年份 B (A != B)。70%概率S做2-4样本混合，
               30%概率不做混合（仅噪声+位移，跨年锚点）。
    """
    years = sorted(year_pool.keys())
    p = year_pool[years[0]][0]['fid'].shape[0]

    while True:
        R_batch = np.zeros((batch_size, p), dtype=np.float32)
        S_batch = np.zeros((batch_size, p), dtype=np.float32)
        y_batch = np.zeros(batch_size, dtype=np.float32)

        for i in range(batch_size):
            noise_level = 0.0001

            if random.random() < 0.5:
                # --- 正样本: 同一年份 + 同等级 ---
                pos_year = random.choice(years)
                pool = year_pool[pos_year]

                # Grade isolation: 仅在同等级内配对，消除等级信号对年份判定的干扰
                grades_in_year = list(set(s['meta']['grade'] for s in pool))
                valid_grades = [g for g in grades_in_year
                                if sum(1 for s in pool if s['meta']['grade'] == g) >= 2]
                if valid_grades:
                    pos_grade = random.choice(valid_grades)
                    grade_indices = [i for i, s in enumerate(pool)
                                     if s['meta']['grade'] == pos_grade]
                else:
                    grade_indices = list(range(len(pool)))

                # 20% no-mix: 不进行线性混合，仅保留原光谱+噪声+位移
                # 目的：在低方差区提供"同年锚点"，教会模型"微小差异也可能是同年"
                if random.random() < 0.2 and len(grade_indices) >= 2:
                    ids = random.sample(grade_indices, 2)
                    n1 = np.random.normal(0, 1, p)
                    R_batch[i] = pool[ids[1]]['fid'] + (n1 - n1.min()) * noise_level
                    n2 = np.random.normal(0, 1, p)
                    S_batch[i] = np.roll(pool[ids[0]]['fid'].copy(),
                                         random.randint(-20, 20)) \
                                 + (n2 - n2.min()) * noise_level
                    y_batch[i] = 1.0
                else:
                    # 常规混合: 2~4 个同等等级样本
                    k = min(random.randint(2, 4), len(grade_indices))
                    ids = random.sample(grade_indices, k)
                    n1 = np.random.normal(0, 1, p)
                    R_batch[i] = pool[ids[-1]]['fid'] + (n1 - n1.min()) * noise_level
                    n2 = np.random.normal(0, 1, p)
                    S_batch[i] = _augment_mix(pool, ids) + (n2 - n2.min()) * noise_level
                    y_batch[i] = 1.0
            else:
                # --- 负样本: 不同年份 ---
                yr_a, yr_b = random.sample(years, 2)
                pool_a, pool_b = year_pool[yr_a], year_pool[yr_b]

                # 30% unmixed negatives: 两段原始光谱直接对比 (仅噪声+位移)
                # 目的: 在低方差区提供"跨年锚点"，对称于正样本的 20% no-mix
                if random.random() < 0.3:
                    idx_a = random.randrange(len(pool_a))
                    idx_b = random.randrange(len(pool_b))
                    n3 = np.random.normal(0, 1, p)
                    R_batch[i] = pool_a[idx_a]['fid'] + (n3 - n3.min()) * noise_level
                    n4 = np.random.normal(0, 1, p)
                    S_batch[i] = np.roll(pool_b[idx_b]['fid'].copy(),
                                         random.randint(-20, 20)) \
                                 + (n4 - n4.min()) * noise_level
                    y_batch[i] = 0.0
                else:
                    # 70% mixed negatives: 保持原有逻辑
                    n3 = np.random.normal(0, 1, p)
                    R_batch[i] = pool_a[random.randrange(len(pool_a))]['fid'] \
                                 + (n3 - n3.min()) * noise_level
                    k = min(random.randint(2, 4), len(pool_b))
                    ids = random.sample(range(len(pool_b)), k)
                    n4 = np.random.normal(0, 1, p)
                    S_batch[i] = _augment_mix(pool_b, ids) + (n4 - n4.min()) * noise_level
                    y_batch[i] = 0.0

        yield (R_batch, S_batch), y_batch


def create_tf_dataset(year_pool, batch_size=8, steps_per_epoch=500):
    """构造 tf.data.Dataset, 每 epoch 执行 steps_per_epoch 个 batch"""
    p = year_pool[sorted(year_pool.keys())[0]][0]['fid'].shape[0]
    output_signature = (
        (tf.TensorSpec(shape=(batch_size, p), dtype=tf.float32),
         tf.TensorSpec(shape=(batch_size, p), dtype=tf.float32)),
        tf.TensorSpec(shape=(batch_size,), dtype=tf.float32)
    )
    ds = tf.data.Dataset.from_generator(
        lambda: year_pair_generator(year_pool, batch_size),
        output_signature=output_signature
    )
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds


# ===================================================================
# Part 4: DeepMID 模型 (与原始架构一致)
# ===================================================================
class SpatialPyramidPooling(Layer):
    def __init__(self, pool_list, **kwargs):
        self.dim_ordering = K.image_data_format()
        self.pool_list = pool_list
        self.num_outputs_per_channel = sum(i*i for i in pool_list)
        super().__init__(**kwargs)

    def build(self, input_shape):
        self.nb_channels = input_shape[3]

    def get_config(self):
        config = {'pool_list': self.pool_list}
        base_config = super().get_config()
        return dict(list(base_config.items()) + list(config.items()))

    def call(self, x, mask=None):
        input_shape = K.shape(x)
        num_rows = input_shape[1]
        num_cols = input_shape[2]
        row_length = [K.cast(num_rows,'float32')/i for i in self.pool_list]
        col_length = [K.cast(num_cols,'float32')/i for i in self.pool_list]
        outputs = []
        for pool_num, num_pool_regions in enumerate(self.pool_list):
            for ix in range(num_pool_regions):
                for iy in range(num_pool_regions):
                    x1 = K.cast(K.round(ix*col_length[pool_num]), 'int32')
                    x2 = K.cast(K.round(ix*col_length[pool_num]+col_length[pool_num]), 'int32')
                    y1 = K.cast(K.round(iy*row_length[pool_num]), 'int32')
                    y2 = K.cast(K.round(iy*row_length[pool_num]+row_length[pool_num]), 'int32')
                    x_crop = x[:, y1:y2, x1:x2, :]
                    pooled_val = K.max(K.reshape(x_crop, (input_shape[0], y2-y1, x2-x1, input_shape[3])),
                                       axis=(1,2))
                    outputs.append(pooled_val)
        if self.dim_ordering == 'channels_last':
            outputs = K.concatenate(outputs, axis=0)
            outputs = K.reshape(outputs, (self.num_outputs_per_channel, input_shape[0], self.nb_channels))
            outputs = K.permute_dimensions(outputs, (1,0,2))
            outputs = K.reshape(outputs, (input_shape[0], self.num_outputs_per_channel*self.nb_channels))
        return outputs


def build_deepmid(input_len, num_conv=8, lr=0.0001):
    """构建 DeepMID 二分类模型"""
    tf.keras.backend.clear_session()
    inp_R = Input(shape=(input_len, 1), name='R')
    inp_S = Input(shape=(input_len, 1), name='S')

    def conv_branch(inp):
        x = layers.Conv1D(32, 5, kernel_initializer='he_normal')(inp)
        x = layers.Activation('relu')(x)
        x = layers.MaxPooling1D(strides=2, padding='valid')(x)
        for _ in range(num_conv):
            x = layers.Conv1D(32, 5, kernel_initializer='he_normal')(x)
            x = layers.Activation('relu')(x)
            x = layers.MaxPooling1D(strides=2, padding='valid')(x)
        return x

    conv_R = conv_branch(inp_R)
    conv_S = conv_branch(inp_S)
    merged = layers.concatenate([conv_R, conv_S], axis=2)
    merged = tf.expand_dims(merged, -1)
    merged = layers.Conv2D(128, (5,5), strides=(2,2), padding='same')(merged)
    merged = layers.Activation('relu')(merged)
    spp = SpatialPyramidPooling([1,2,3,4])(merged)
    dense = layers.Dense(100, activation='relu')(spp)
    dense = layers.Dropout(0.2)(dense)
    out = layers.Dense(1, activation='sigmoid')(dense)

    model = models.Model(inputs=[inp_R, inp_S], outputs=out)
    model.compile(optimizer=Adam(learning_rate=lr),
                  loss='binary_crossentropy', metrics=['accuracy'])
    return model


# ===================================================================
# Part 5: 预训练可视化 — 1Y/3Y/7Y 叠图
# ===================================================================
def plot_year_overlay(year_pool, save_path='result/tea_age_DMSO_overlay.png'):
    """抽取各年份典型光谱, 绘制叠图, 标注 6.5-8.0 ppm 芳香区"""
    os.makedirs('result', exist_ok=True)
    fig, (ax_top, ax_zoom) = plt.subplots(2, 1, figsize=(12, 8))

    colors = {'1Y': '#2E86AB', '3Y': '#A23B72', '7Y': '#F18F01'}
    ppm = year_pool['1Y'][0]['ppm']  # all same ppm axis

    for yr in ['1Y', '3Y', '7Y']:
        # 取该年份所有光谱的中位数作为"典型光谱"
        stack = np.stack([s['fid'] for s in year_pool[yr]], axis=0)
        median_spec = np.median(stack, axis=0)
        ax_top.plot(ppm, median_spec, color=colors[yr], linewidth=1.2, label=f'{yr} (n={len(year_pool[yr])})')
        ax_zoom.plot(ppm, median_spec, color=colors[yr], linewidth=1.5, label=f'{yr}')

    # 全谱
    ax_top.set_xlim(10.7, 0.3)
    ax_top.invert_xaxis()
    ax_top.set_ylabel('Intensity (normalized)')
    ax_top.legend(fontsize=10)
    ax_top.set_title('DMSO White Tea — Median 1H-NMR by Age (Full Range)')

    # 芳香区 6.5-8.0 ppm 放大
    ax_zoom.set_xlim(8.0, 6.5)
    ax_zoom.invert_xaxis()
    ax_zoom.set_ylabel('Intensity (normalized)')
    ax_zoom.set_xlabel('Chemical Shift (ppm)')
    ax_zoom.legend(fontsize=10)
    ax_zoom.set_title('Aromatic Region 6.5–8.0 ppm (Zoom)')
    # 灰色半透明标注芳香区
    ax_zoom.axvspan(6.5, 8.0, alpha=0.08, color='gray')

    plt.tight_layout()
    fig.savefig(save_path, dpi=150)
    plt.close(fig)
    print(f'[Plot] Year overlay saved to {save_path}')

    # 文本分析
    print('\n[Analysis] 6.5-8.0 ppm aromatic region:')
    for yr in ['1Y', '3Y', '7Y']:
        stack = np.stack([s['fid'] for s in year_pool[yr]], axis=0)
        median_spec = np.median(stack, axis=0)
        # 找到芳香区的 ppm 索引
        mask = (ppm <= 8.0) & (ppm >= 6.5)
        aromatic_intensity = np.mean(median_spec[mask])
        aromatic_std = np.std(median_spec[mask])
        print(f'  {yr}: mean_intensity={aromatic_intensity:.6f}, std={aromatic_std:.6f}')
    print('  Interpretation: Changes in aromatic region may reflect')
    print('  polyphenol/flavonoid degradation over aging years.')


# ===================================================================
# Part 6: 数据分析函数
# ===================================================================

def export_training_metrics(history, save_dir='result/tea_age_DMSO'):
    """
    导出每个 Epoch 的训练指标为 JSON + CSV。
    输出: result/tea_age_DMSO/metrics.csv, result/tea_age_DMSO/metrics.json
    """
    import json, csv
    os.makedirs(save_dir, exist_ok=True)

    h = history.history
    epochs = list(range(1, len(h['loss'])+1))

    # CSV
    csv_path = os.path.join(save_dir, 'metrics.csv')
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch','loss','accuracy','val_loss','val_accuracy'])
        for i, ep in enumerate(epochs):
            writer.writerow([ep,
                f'{h["loss"][i]:.6f}',
                f'{h["accuracy"][i]:.6f}',
                f'{h["val_loss"][i]:.6f}',
                f'{h["val_accuracy"][i]:.6f}'])
    print(f'[Metrics] CSV -> {csv_path}')

    # JSON
    json_path = os.path.join(save_dir, 'metrics.json')
    metrics_json = {
        'epochs': len(epochs),
        'best_val_accuracy': float(max(h['val_accuracy'])),
        'best_epoch': int(np.argmax(h['val_accuracy']) + 1),
        'final_val_accuracy': float(h['val_accuracy'][-1]),
        'series': {k: [float(v) for v in h[k]] for k in h}
    }
    with open(json_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f'[Metrics] JSON -> {json_path}')
    return metrics_json


def generate_misclassification_report(model, year_pool, n_samples=200):
    """
    在固定验证集上运行预测，输出 top-10 误判样本的详细信息。
    报告内容：样本年份、预测概率、偏离程度，辅助判断是否由加工工艺干扰导致。
    """
    years = sorted(year_pool.keys())
    p = year_pool[years[0]][0]['fid'].shape[0]

    print(f'\n[Misclass] Generating validation set ({n_samples} pairs) for error analysis...')

    # 构造固定验证集（带元数据标签）
    records = []
    R_arr = np.zeros((n_samples, p), dtype=np.float32)
    S_arr = np.zeros((n_samples, p), dtype=np.float32)
    y_true = np.zeros(n_samples, dtype=np.float32)

    noise_level = 0.0001
    for i in range(n_samples):
        if random.random() < 0.5:
            # pos
            yr = random.choice(years)
            pool = year_pool[yr]
            ids = random.sample(range(len(pool)), min(3, len(pool)))
            labels = [pool[j]['name'] for j in ids]
            k = len(labels)
            n1 = np.random.normal(0, 1, p)
            R_arr[i] = pool[ids[-1]]['fid'] + (n1 - n1.min()) * noise_level
            n2 = np.random.normal(0, 1, p)
            S_arr[i] = _augment_mix(pool, ids) + (n2 - n2.min()) * noise_level
            y_true[i] = 1.0
            records.append({'label': 1, 'year': yr, 'names': labels,
                            'type': f'{yr}/same({k}mix)'})
        else:
            # neg
            yr_a, yr_b = random.sample(years, 2)
            pool_a, pool_b = year_pool[yr_a], year_pool[yr_b]
            n3 = np.random.normal(0, 1, p)
            R_arr[i] = pool_a[random.randrange(len(pool_a))]['fid'] + (n3 - n3.min()) * noise_level
            ids_b = random.sample(range(len(pool_b)), min(3, len(pool_b)))
            n4 = np.random.normal(0, 1, p)
            S_arr[i] = _augment_mix(pool_b, ids_b) + (n4 - n4.min()) * noise_level
            y_true[i] = 0.0
            labels_b = [pool_b[j]['name'] for j in ids_b]
            records.append({'label': 0, 'year_R': yr_a, 'year_S': yr_b,
                            'names': labels_b,
                            'type': f'{yr_a} vs {yr_b}'})

    # 预测
    y_pred = model.predict([R_arr.reshape(-1, p, 1), S_arr.reshape(-1, p, 1)],
                           batch_size=8, verbose=0).flatten()

    # 计算误差 = |y_pred - y_true|
    errors = np.abs(y_pred - y_true)
    top10_idx = np.argsort(errors)[-10:][::-1]

    print(f'\n  Top-10 Misclassified Samples (highest |pred - true|):')
    print(f'  {"Rank":<5} {"True":<5} {"Pred":<8} {"Error":<8} {"Year(s)":<20} {"File(s)"}')
    print(f'  {"-"*5} {"-"*5} {"-"*8} {"-"*8} {"-"*20} {"-"*40}')
    for rank, idx in enumerate(top10_idx, 1):
        rec = records[idx]
        name_str = rec.get('names', ['—'])[0][:55] if 'names' in rec else '—'
        print(f'  {rank:<5} {rec["label"]:<5.0f} {y_pred[idx]:<8.4f} '
              f'{errors[idx]:<8.4f} {rec["type"]:<20} {name_str}')

    # 年份倾向分析
    print(f'\n  Error breakdown by pair type:')
    type_errors = defaultdict(list)
    for i, rec in enumerate(records):
        type_errors[rec['type']].append(errors[i])
    for t, errs in sorted(type_errors.items()):
        print(f'    {t:<20}: mean_err={np.mean(errs):.4f}, max_err={np.max(errs):.4f}, n={len(errs)}')

    return records, y_pred, y_true


def extract_spp_activations(model, year_pool):
    """
    提取 SPP 层激活向量，对比 1Y/3Y/7Y 典型样本在各金字塔尺度下的激活强度。
    返回各年份在 [1,2,3,4] 四个尺度上的平均激活值。
    """
    # 定位 SPP 层
    spp_layer = None
    for layer in model.layers:
        if 'spatial_pyramid_pooling' in layer.name.lower():
            spp_layer = layer
            break
    if spp_layer is None:
        print('[SPP] SPP layer not found — skipping activation analysis')
        return None

    # 构建 SPP 特征提取子模型
    spp_model = models.Model(inputs=model.input, outputs=spp_layer.output)
    years = sorted(year_pool.keys())
    p = year_pool[years[0]][0]['fid'].shape[0]
    pool_sizes = [1, 2, 3, 4]
    total_channels = sum(s*s for s in pool_sizes) * 128  # 128 = Conv2D filters

    print(f'\n[SPP] Extracting activations for {years}...')
    print(f'[SPP] SPP output dim = {total_channels}  (pool_sizes={pool_sizes}, filters=128)')

    results = {}
    for yr in years:
        # 取该年份所有样本作为 R 输入 + 自身中位数作为 S 输入
        pool = year_pool[yr]
        n_yr = len(pool)
        median_s = np.median(np.stack([s['fid'] for s in pool], axis=0), axis=0)

        R_batch = np.zeros((n_yr, p), dtype=np.float32)
        S_batch = np.tile(median_s, (n_yr, 1)).astype(np.float32)
        for i, s in enumerate(pool):
            R_batch[i] = s['fid']

        acts = spp_model.predict([R_batch.reshape(-1, p, 1), S_batch.reshape(-1, p, 1)],
                                  batch_size=8, verbose=0)
        # acts shape: (n_yr, total_channels)

        # 按金字塔尺度拆分: [1^2, 2^2, 3^2, 4^2] * 128 filters
        channels_per_scale = [s*s*128 for s in pool_sizes]
        mean_by_scale = []
        offset = 0
        for sz, n_ch in zip(pool_sizes, channels_per_scale):
            scale_act = acts[:, offset:offset+n_ch]
            mean_by_scale.append(float(np.mean(scale_act)))
            offset += n_ch
        results[yr] = mean_by_scale

    # 打印报告
    print(f'\n  SPP Activation Report (mean activation per pyramid scale):')
    header = f'  {"Year":<6} ' + ' '.join(f'{"S"+str(s)+"x"+str(s):<16}' for s in pool_sizes)
    print(header)
    print('  ' + '-' * (6 + 16*len(pool_sizes)))
    for yr in years:
        vals = ' '.join(f'{v:<16.6f}' for v in results[yr])
        print(f'  {yr:<6} {vals}')

    # 解释性文本
    print(f'\n  Interpretation:')
    max_scale_idx = {yr: int(np.argmax(vals)) for yr, vals in results.items()}
    for yr in years:
        s = pool_sizes[max_scale_idx[yr]]
        print(f'    {yr}: strongest at S{s}x{s} — '
              f'{"global spectral envelope" if s==1 else ("mid-scale peak clusters" if s<=3 else "local fine splitting")}')

    return results


# ===================================================================
# Part 6B: 数据分割 — 分层抽样物理隔离
# ===================================================================
_HOLDOUT_LIST_FILE = 'model/tea_age_DMSO/holdout_dirs.json'

def split_train_holdout(data_dir='data_processed/DMSO_FLAT', holdout_frac=0.10, seed=42):
    """
    按年份分层抽样，物理隔离 10% 子目录作为盲测集。
    隔离列表写入 JSON，保证可复现。
    返回 (train_dirs, holdout_dirs)
    """
    import json
    all_dirs = sorted([d for d in os.listdir(data_dir)
                       if os.path.isdir(os.path.join(data_dir, d))])
    parsed_dirs = []  # list of (dir_name, year)
    for d in all_dirs:
        meta = parse_filename(d)
        if meta and meta['solvent'] == 'DMSO':
            parsed_dirs.append((d, meta['year']))
    valid_set = {d for d, _ in parsed_dirs}  # 仅目录名集合
    print(f'[Split] {len(parsed_dirs)} valid DMSO directories found')

    # 按年份分层
    by_year = defaultdict(list)
    for d, yr in parsed_dirs:
        by_year[yr].append(d)

    rng = random.Random(seed)
    holdout_dirs = []
    for yr in sorted(by_year):
        dirs = sorted(by_year[yr])
        n_hold = max(1, int(len(dirs) * holdout_frac))
        selected = rng.sample(dirs, n_hold)
        holdout_dirs.extend(selected)
        print(f'  {yr}: {len(dirs)} total -> {n_hold} held out: {selected}')

    holdout_set = set(holdout_dirs)
    train_dirs = sorted(d for d in valid_set if d not in holdout_set)

    print(f'[Split] Train: {len(train_dirs)} dirs, Holdout: {len(holdout_dirs)} dirs')

    # 写入 JSON
    os.makedirs(os.path.dirname(_HOLDOUT_LIST_FILE), exist_ok=True)
    with open(_HOLDOUT_LIST_FILE, 'w') as f:
        json.dump({'holdout': sorted(holdout_dirs), 'train': sorted(train_dirs),
                   'seed': seed, 'date': '2026-05-05'}, f, indent=2)
    print(f'[Split] Holdout list saved to {_HOLDOUT_LIST_FILE}')
    return train_dirs, holdout_dirs


def predict_on_holdout(model, year_pool):
    """
    真盲测：对 year_pool 中每个样本，与其他所有样本做 pairwise 预测。
    输出 Excel 友好的 CSV 报告，含等级/品牌/年份中文名。
    """
    spectra = []
    for yr in sorted(year_pool):
        spectra.extend(year_pool[yr])
    n = len(spectra)
    if n == 0:
        print('[Predict] No holdout spectra to evaluate.')
        return

    p = spectra[0]['fid'].shape[0]
    print(f'\n[Predict] Holdout set: {n} spectra')
    print(f'[Predict] Running pairwise evaluation ({n}x{n} = {n*n} pairs)...')

    results = []
    for i in tqdm(range(n), desc='Holdout predict'):
        si = spectra[i]
        R_batch = np.zeros((n, p), dtype=np.float32)
        S_batch = np.zeros((n, p), dtype=np.float32)
        noise_level = 0.0001
        for j in range(n):
            n_r = np.random.normal(0, 1, p)
            R_batch[j] = si['fid'] + (n_r - n_r.min()) * noise_level
            n_s = np.random.normal(0, 1, p)
            S_batch[j] = np.roll(spectra[j]['fid'].copy(), random.randint(-20, 20)) \
                         + (n_s - n_s.min()) * noise_level

        yp = model.predict([R_batch.reshape(-1, p, 1), S_batch.reshape(-1, p, 1)],
                           batch_size=8, verbose=0).flatten()

        for j in range(n):
            sj = spectra[j]
            true_label = 1 if si['year'] == sj['year'] else 0
            pred_label = 1 if yp[j] >= 0.5 else 0
            correct = (true_label == pred_label)
            results.append({
                'R_file': si['name'],
                'R_grade': si['meta']['grade_cn'],
                'R_brand': si['meta']['brand_cn'],
                'R_year':  si['year'],
                'S_file': sj['name'],
                'S_grade': sj['meta']['grade_cn'],
                'S_brand': sj['meta']['brand_cn'],
                'S_year':  sj['year'],
                'prob': float(yp[j]),
                'true': true_label,
                'pred': pred_label,
                'correct': correct,
            })

    # 汇总
    correct_n = sum(1 for r in results if r['correct'])
    acc = correct_n / len(results)
    print(f'\n[Predict] Holdout pairwise accuracy: {acc:.4f} ({correct_n}/{len(results)})')

    # 按年份对汇总
    print(f'\n[Predict] Per-year-pair breakdown:')
    from collections import Counter
    pair_stats = defaultdict(lambda: {'correct': 0, 'total': 0})
    for r in results:
        key = f'{r["R_year"]} vs {r["S_year"]}'
        pair_stats[key]['total'] += 1
        if r['correct']:
            pair_stats[key]['correct'] += 1
    for key in sorted(pair_stats):
        st = pair_stats[key]
        print(f'  {key:<12}: acc={st["correct"]/st["total"]:.4f} ({st["correct"]}/{st["total"]})')

    # 保存 CSV
    import csv
    csv_path = os.path.join('result', 'tea_age_DMSO_holdout_predictions.csv')
    os.makedirs('result', exist_ok=True)
    fieldnames = ['R_file','R_grade','R_brand','R_year',
                  'S_file','S_grade','S_brand','S_year',
                  'prob','true','pred','correct']
    with open(csv_path, 'w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)
    print(f'[Predict] Report saved to {csv_path}')
    return acc


# ===================================================================
# Part 7: 训练主流程
# ===================================================================
if __name__ == '__main__':
    import traceback, json
    print('='*55)
    print('  DeepMID_TeaAge — White Tea Year Classification')
    print('  Solvent: DMSO only  |  Architecture: Siamese CNN+SPP')
    print('='*55)

    # ---- 训练/预测开关（来自 Project_Handbook_v2） ----
    # bTrain = True   # True=训练模式, False=盲测模式
    bTrain = False   # DMSO Phase 2: 盲测模式
    try:
        DATA_DIR = 'data_processed/DMSO_FLAT'
        if not os.path.isdir(DATA_DIR):
            print(f'[FATAL] Data directory not found: {DATA_DIR}')
            sys.exit(1)

        all_entries = os.listdir(DATA_DIR)
        all_dirs = [d for d in all_entries if os.path.isdir(os.path.join(DATA_DIR, d))]
        print(f'[Check] {DATA_DIR}/ : {len(all_dirs)} subdirectories found')
        if len(all_dirs) == 0:
            print(f'[FATAL] No subdirectories found in {DATA_DIR}')
            sys.exit(1)

        BATCH = 8
        STEPS_PER_EPOCH = 500
        EPOCHS = 15
        VAL_STEPS = 100
        MODEL_DIR = os.path.join('model', 'tea_age_DMSO')
        MODEL_PATH = os.path.join(MODEL_DIR, 'tea_age_DMSO.h5')

        # ================================================================
        # 分支 1: 训练模式
        # ================================================================
        if bTrain:
            print('\n[MODE] TRAINING — will physically hold out 20% as blind test set')

            # 分层抽样 (20% holdout, DMSO 81 spectra → ~16 blind test spectra)
            train_dirs, holdout_dirs = split_train_holdout(DATA_DIR, holdout_frac=0.20, seed=42)

            # 打印标签诊断
            print(f'\n[Check] Parsing first 5 TRAIN directories:')
            parsed_count = 0
            for d in train_dirs[:10]:
                meta = parse_filename(d)
                if meta is None:
                    continue
                parsed_count += 1
                print(f'  [{parsed_count}] {d}')
                print(f'       -> grade={meta["grade_cn"]}({meta["grade"]}), '
                      f'brand={meta["brand_cn"]}({meta["brand"]}), '
                      f'year={meta["year"]}, '
                      f'location={meta["loc_cn"]}({meta["location"]})')
                if parsed_count >= 5:
                    break

            # 加载训练数据（仅白名单）
            print(f'\n[Load] Reading TRAIN spectra (allowed={len(train_dirs)} dirs)...')
            train_pool = load_d2o_spectra(DATA_DIR, allowed_dirs=train_dirs)
            years = sorted(train_pool.keys())
            if len(years) < 2:
                print(f'[FATAL] Need >=2 year groups, got {len(years)}: {years}')
                sys.exit(1)
            input_len = train_pool[years[0]][0]['fid'].shape[0]
            print(f'[Info] Input dim={input_len}, years={years}')

            # 保存 holdout 目录名列表（JSON 已由 split_train_holdout 写入）

            # 预训练可视化（基于训练集）
            plot_year_overlay(train_pool)

            # 构建 tf.data 管道（训练+在线验证均使用 train_pool）
            print(f'\n[Data] Building tf.data pipeline (batch={BATCH})...')
            train_ds = create_tf_dataset(train_pool, batch_size=BATCH, steps_per_epoch=STEPS_PER_EPOCH)
            valid_ds = create_tf_dataset(train_pool, batch_size=BATCH, steps_per_epoch=VAL_STEPS)

            # 构建并训练模型
            model = build_deepmid(input_len, num_conv=8, lr=0.0001)
            model.summary()
            print(f'\n[Train] Starting {EPOCHS} epochs, batch={BATCH}, steps/epoch={STEPS_PER_EPOCH}')
            history = model.fit(
                train_ds, steps_per_epoch=STEPS_PER_EPOCH, epochs=EPOCHS,
                validation_data=valid_ds, validation_steps=VAL_STEPS,
                workers=1, use_multiprocessing=False, verbose=1)

            # 保存模型
            os.makedirs(MODEL_DIR, exist_ok=True)
            model.save(MODEL_PATH)
            import pickle
            with open(os.path.join(MODEL_DIR, 'tea_age_DMSO_history.pkl'), 'wb') as f:
                pickle.dump(history.history, f)
            print(f'[Save] Model -> {MODEL_PATH}')

            # 绘制曲线
            fig, ax1 = plt.subplots(figsize=(7, 5))
            ax1.set_xlabel('Epoch'); ax1.set_ylabel('Accuracy', color='green')
            ax1.plot(history.history['accuracy'], 'g-', label='train_acc')
            ax1.plot(history.history['val_accuracy'], 'b-', label='val_acc')
            ax1.legend(loc='upper left')
            ax2 = ax1.twinx(); ax2.set_ylabel('Loss', color='red')
            ax2.plot(history.history['loss'], 'r--', label='train_loss')
            ax2.plot(history.history['val_loss'], 'm--', label='val_loss')
            ax2.legend(loc='upper right')
            plt.title('DeepMID_TeaAge — DMSO Year Classification (Train Set Only)')
            fig.tight_layout()
            fig.savefig(os.path.join('result', 'tea_age_DMSO_loss_acc.png'), dpi=150)
            plt.close(fig)
            print('[Plot] Loss/Accuracy saved to result/tea_age_DMSO_loss_acc.png')

            export_training_metrics(history)
            generate_misclassification_report(model, train_pool, n_samples=200)
            extract_spp_activations(model, train_pool)

            print('\n' + '='*55)
            print('  Training Complete — Key Metrics')
            print('='*55)
            for ep in range(EPOCHS):
                print(f'  Epoch {ep+1:2d}: loss={history.history["loss"][ep]:.4f}  '
                      f'acc={history.history["accuracy"][ep]:.4f}  '
                      f'val_loss={history.history["val_loss"][ep]:.4f}  '
                      f'val_acc={history.history["val_accuracy"][ep]:.4f}')
            print('='*55)
            print(f'  Best val_acc: {max(history.history["val_accuracy"]):.4f} at epoch '
                  f'{np.argmax(history.history["val_accuracy"])+1}')
            print(f'  Final val_acc: {history.history["val_accuracy"][-1]:.4f}')
            print('='*55)
            print(f'\n[Info] Holdout set ({len(holdout_dirs)} dirs) was NEVER seen during training.')
            print(f'[Info] To test on holdout: set bTrain=False and run again.')
            print(f'[Info] Holdout list: {_HOLDOUT_LIST_FILE}')

        # ================================================================
        # 分支 2: 盲测模式
        # ================================================================
        else:
            print('\n[MODE] PREDICTION — loading holdout blind test set')

            if not os.path.exists(MODEL_PATH):
                print(f'[FATAL] Model not found: {MODEL_PATH} — train first!')
                sys.exit(1)
            if not os.path.exists(_HOLDOUT_LIST_FILE):
                print(f'[FATAL] Holdout list not found: {_HOLDOUT_LIST_FILE} — train first!')
                sys.exit(1)

            with open(_HOLDOUT_LIST_FILE) as f:
                split_info = json.load(f)
            holdout_dirs = split_info['holdout']
            print(f'[Predict] Holdout set: {len(holdout_dirs)} directories')
            for d in sorted(holdout_dirs):
                meta = parse_filename(d)
                if meta:
                    print(f'  {d} -> {meta["grade_cn"]} | {meta["brand_cn"]} | {meta["year"]} | {meta["loc_cn"]}')

            # 加载盲测数据（仅禁区目录）
            holdout_pool = load_d2o_spectra(DATA_DIR, allowed_dirs=holdout_dirs)
            years = sorted(holdout_pool.keys())
            input_len = holdout_pool[years[0]][0]['fid'].shape[0]

            # 加载模型
            model = models.load_model(MODEL_PATH,
                                      custom_objects={'SpatialPyramidPooling': SpatialPyramidPooling})
            print(f'[Predict] Model loaded from {MODEL_PATH}')

            # 盲测评估
            acc = predict_on_holdout(model, holdout_pool)
            print(f'\n[Predict] Blind test accuracy on holdout set: {acc:.4f}')

        print('\nDone.')

    except Exception:
        print('\n' + '!'*55)
        print('  FATAL ERROR — traceback below:')
        print('!'*55)
        traceback.print_exc()
        sys.exit(1)
