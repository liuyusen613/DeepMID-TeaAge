#!/usr/bin/env python3
import os
import re

def parse_folder_name(folder_name):
    """解析文件夹名称，提取品种、年份、产地等信息"""
    parts = folder_name.split(' - ')
    if len(parts) < 6:
        return None

    # 提取品种、年份、产地信息（从第3个部分）
    detail_part = parts[2]
    if not detail_part:
        return None

    # 提取品种信息
    if '银针' in detail_part:
        variety = '银针'
    elif '牡丹' in detail_part:
        variety = '牡丹'
    elif '寿眉' in detail_part:
        variety = '寿眉'
    else:
        return None

    # 提取年份
    year_match = re.search(r'(\d) 年', detail_part)
    if not year_match:
        return None
    year = year_match.group(1) + 'Y'

    # 提取产地
    if '广福' in detail_part:
        origin = '广福'
    elif '天湖' in detail_part:
        origin = '天湖'
    elif '大延' in detail_part:
        origin = '大延'
    else:
        return None

    # 提取地区（福鼎或福州，从第4个部分）
    region_part = parts[3]
    if '福鼎' in region_part:
        region = '福鼎'
    elif '福州' in region_part:
        region = '福州'
    else:
        return None

    # 提取平行标签（从最后一个部分）
    parallel_part = parts[-1]
    if parallel_part == '1':
        parallel = '1'
    elif parallel_part == '2':
        parallel = '2'
    else:
        return None

    # 映射到标准格式
    variety_map = {'银针': 'YZ', '牡丹': 'MD', '寿眉': 'SM'}
    origin_map = {'广福': 'GF', '天湖': 'TH', '大延': 'DY'}
    region_map = {'福鼎': 'FD', '福州': 'FZ'}

    variety_code = variety_map[variety]
    origin_code = origin_map[origin]
    region_code = region_map[region]

    # 构造目标路径
    level1 = variety_code
    level2 = year
    level3 = f"{region_code}_{origin_code}_{parallel}"

    return level1, level2, level3

def main():
    source_dir = r"d:\DeepMID-main\白茶FID-大创"
    target_base = r"d:\DeepMID-main\white_tea_library"

    print("开始执行文件夹复制操作...")
    print("=" * 100)

    copied_count = 0
    skipped_count = 0

    for root, dirs, files in os.walk(source_dir):
        for dir_name in dirs:
            if dir_name.endswith(' - 1') or dir_name.endswith(' - 2'):
                parsed = parse_folder_name(dir_name)
                if parsed:
                    level1, level2, level3 = parsed
                    source_path = os.path.join(root, dir_name)
                    target_path = os.path.join(target_base, level1, level2, level3)

                    # 创建目标目录
                    os.makedirs(os.path.dirname(target_path), exist_ok=True)

                    # 复制文件夹
                    print(f"复制: {source_path} -> {target_path}")
                    os.system(f'cp -r "{source_path}" "{target_path}"')

                    copied_count += 1
                else:
                    skipped_count += 1
            else:
                skipped_count += 1

    print("=" * 100)
    print(f"操作完成！成功复制 {copied_count} 个文件夹，跳过 {skipped_count} 个文件夹")

if __name__ == "__main__":
    main()