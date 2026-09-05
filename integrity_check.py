#!/usr/bin/env python3
import os
import hashlib
import shutil
from datetime import datetime

def get_file_info(filepath):
    """获取文件信息：大小和修改时间"""
    if not os.path.exists(filepath):
        return None
    stat = os.stat(filepath)
    return {
        'size': stat.st_size,
        'mtime': stat.st_mtime,
        'path': filepath
    }

def scan_directory_integrity(base_dir):
    """扫描目录完整性并生成报告"""
    print("=" * 120)
    print("数据完整性侦察报告")
    print("=" * 120)

    audit_results = []
    total_scattered = 0
    total_redundant = 0
    total_orphan = 0

    bruker_core_files = ['fid', 'acqus', 'acqu']
    required_files = ['fid', 'acqus']

    # 遍历所有三级目录
    for root, dirs, files in os.walk(base_dir):
        if root.count(os.sep) == base_dir.count(os.sep) + 2:
            # 找出数字文件夹
            numeric_folders = [d for d in dirs if d.startswith(tuple('0123456789'))]

            # 检查散落的Bruker文件
            scattered_files = {}
            for item in bruker_core_files + ['pdata']:
                item_path = os.path.join(root, item)
                if os.path.exists(item_path):
                    if item == 'pdata':
                        # 检查pdata/1/1r是否存在
                        pdata_1r = os.path.join(item_path, '1', '1r')
                        if os.path.exists(pdata_1r):
                            scattered_files['pdata'] = get_file_info(pdata_1r)
                    else:
                        scattered_files[item] = get_file_info(item_path)

            # 检查每个数字文件夹的完整性
            numeric_data = {}
            for folder in numeric_folders:
                folder_path = os.path.join(root, folder)
                folder_files = {}

                for item in bruker_core_files:
                    item_path = os.path.join(folder_path, item)
                    if os.path.exists(item_path):
                        folder_files[item] = get_file_info(item_path)

                # 检查pdata
                pdata_path = os.path.join(folder_path, 'pdata', '1', '1r')
                if os.path.exists(pdata_path):
                    folder_files['pdata'] = get_file_info(pdata_path)

                numeric_data[folder] = folder_files

            # 分析完整性状态
            status = "完整"
            missing_files = []

            if not numeric_folders and scattered_files:
                # 只有散落文件，没有数字文件夹
                status = "待整合"
                total_orphan += 1
            elif numeric_folders and scattered_files:
                # 同时存在数字文件夹和散落文件
                # 比较fid文件
                if 'fid' in scattered_files:
                    for folder, folder_files in numeric_data.items():
                        if 'fid' in folder_files:
                            if (scattered_files['fid']['size'] == folder_files['fid']['size'] and
                                scattered_files['fid']['mtime'] == folder_files['fid']['mtime']):
                                status = "冗余备份"
                                total_redundant += 1
                                break
                    else:
                        status = "混合状态"
            elif numeric_folders and not scattered_files:
                # 只有数字文件夹
                status = "规范"

            # 检查必需文件是否缺失
            if numeric_folders:
                has_fid = any('fid' in data for data in numeric_data.values())
                has_acqus = any('acqus' in data for data in numeric_data.values())

                if not has_fid:
                    missing_files.append('fid')
                if not has_acqus:
                    missing_files.append('acqus')

                if missing_files:
                    status = f"缺失 {'、'.join(missing_files)}"

            # 记录结果
            audit_results.append({
                'path': root,
                'numeric_folders': numeric_folders,
                'scattered_files': list(scattered_files.keys()),
                'status': status,
                'numeric_data': numeric_data,
                'scattered_data': scattered_files
            })

    # 生成报告
    for result in audit_results:
        print(f"\n[{result['path']}]")
        print(f"   状态: {result['status']}")
        print(f"   数字文件夹: {result['numeric_folders']}")
        print(f"   散落文件: {result['scattered_files']}")

        if result['status'] == '混合状态':
            total_scattered += 1
            print("   [WARNING] 发现混合状态，需要手动检查")

    print("\n" + "=" * 120)
    print("统计摘要:")
    print(f"  待整合的孤立数据: {total_orphan}")
    print(f"  冗余备份文件: {total_redundant}")
    print(f"  需要检查的混合状态: {total_scattered}")
    print("=" * 120)

    return audit_results

def generate_integration_plan(audit_results):
    """生成整合方案"""
    print("\n" + "=" * 120)
    print("非破坏性整合方案")
    print("=" * 120)

    integration_plan = []
    recycle_bin = os.path.join(base_dir, "Recycle_Bin_Temp")
    unassigned_folder = "999 - Unassigned_Original_Data"

    for result in audit_results:
        if result['status'] in ['待整合', '混合状态']:
            path = result['path']
            plan = {
                'source': path,
                'actions': [],
                'target_folders': []
            }

            # 为孤立数据创建999文件夹
            if result['status'] == '待整合' and result['scattered_files']:
                unassigned_path = os.path.join(path, unassigned_folder)
                plan['target_folders'].append(unassigned_path)

                for file in result['scattered_files']:
                    if file != 'pdata':
                        src = os.path.join(path, file)
                        dst = os.path.join(unassigned_path, file)
                        plan['actions'].append(f"移动: {src} -> {dst}")

            # 处理混合状态
            elif result['status'] == '混合状态':
                # 将冗余文件移动到回收站
                for file in result['scattered_files']:
                    src = os.path.join(path, file)
                    dst = os.path.join(recycle_bin, os.path.basename(path), file)
                    plan['actions'].append(f"移动: {src} -> {dst}")

            integration_plan.append(plan)

    # 显示整合方案
    for i, plan in enumerate(integration_plan, 1):
        print(f"\n{i}. {plan['source']}")
        for action in plan['actions']:
            print(f"   {action}")

    print("\n" + "=" * 120)
    print("整合操作总结:")
    print(f"  需要创建 {unassigned_folder} 文件夹: {len([p for p in integration_plan if p['target_folders']])} 个")
    print(f"  需要移动的文件总数: {sum(len(p['actions']) for p in integration_plan)} 个")
    print("=" * 120)

    return integration_plan

if __name__ == "__main__":
    base_dir = r"d:\DeepMID-main\white_tea_library"
    audit_results = scan_directory_integrity(base_dir)
    integration_plan = generate_integration_plan(audit_results)
    print("\n请确认是否执行此整合方案 (yes/no):")