#!/usr/bin/env python3
import os
import shutil

def check_three_level_dirs(base_dir):
    """手动检查三级目录的完整性"""
    print("=" * 120)
    print("手动完整性检查")
    print("=" * 120)

    problems_found = []
    recycle_bin = os.path.join(base_dir, "Recycle_Bin_Temp")

    # 遍历一级目录（品种）
    for level1 in os.listdir(base_dir):
        level1_path = os.path.join(base_dir, level1)
        if not os.path.isdir(level1_path) or level1 in ['Recycle_Bin_Temp']:
            continue

        # 遍历二级目录（年份）
        for level2 in os.listdir(level1_path):
            level2_path = os.path.join(level1_path, level2)
            if not os.path.isdir(level2_path):
                continue

            # 遍历三级目录（产地_平行样）
            for level3 in os.listdir(level2_path):
                level3_path = os.path.join(level2_path, level3)
                if not os.path.isdir(level3_path):
                    continue

                # 检查这个三级目录的内容
                items = os.listdir(level3_path)

                # 找出数字文件夹
                numeric_folders = [item for item in items if item.startswith(tuple('0123456789'))]

                # 找出散落的Bruker文件
                scattered_files = []
                for item in items:
                    if item in ['fid', 'acqu', 'acqus', 'pulseprogram', 'specpar', 'pdata',
                               'shimvalues', 'audita.txt', 'format.temp', 'scon2', 'uxnmr.info', 'uxnmr.par']:
                        scattered_files.append(item)

                # 报告问题
                if scattered_files and numeric_folders:
                    print(f"\n[问题] {level1}/{level2}/{level3}")
                    print(f"  数字文件夹: {numeric_folders}")
                    print(f"  散落文件: {scattered_files}")
                    problems_found.append({
                        'path': level3_path,
                        'numeric': numeric_folders,
                        'scattered': scattered_files,
                        'action': 'move_to_recycle'
                    })

                elif scattered_files and not numeric_folders:
                    print(f"\n[孤立数据] {level1}/{level2}/{level3}")
                    print(f"  散落文件: {scattered_files}")
                    problems_found.append({
                        'path': level3_path,
                        'numeric': [],
                        'scattered': scattered_files,
                        'action': 'create_999_folder'
                    })

    print("\n" + "=" * 120)
    print(f"共发现 {len(problems_found)} 个需要处理的问题")
    print("=" * 120)

    return problems_found, recycle_bin

def execute_integration(problems, recycle_bin):
    """执行整合操作"""
    print("\n" + "=" * 120)
    print("开始执行整合操作")
    print("=" * 120)

    # 创建回收站
    os.makedirs(recycle_bin, exist_ok=True)

    processed = 0

    for problem in problems:
        path = problem['path']
        action = problem['action']

        print(f"\n处理: {path}")
        print(f"  操作类型: {action}")

        if action == 'move_to_recycle':
            # 将散落文件移动到回收站
            for item in problem['scattered']:
                src = os.path.join(path, item)
                dst = os.path.join(recycle_bin, os.path.basename(path), item)
                try:
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    if os.path.isfile(src):
                        shutil.move(src, dst)
                        print(f"    移动文件: {item}")
                    elif os.path.isdir(src):
                        shutil.move(src, dst)
                        print(f"    移动目录: {item}")
                    processed += 1
                except Exception as e:
                    print(f"    错误: {e}")

        elif action == 'create_999_folder':
            # 创建999文件夹并移动数据
            unassigned_folder = os.path.join(path, "999 - Unassigned_Original_Data")
            os.makedirs(unassigned_folder, exist_ok=True)
            print(f"    创建文件夹: {os.path.basename(unassigned_folder)}")

            for item in problem['scattered']:
                src = os.path.join(path, item)
                dst = os.path.join(unassigned_folder, item)
                try:
                    if os.path.isfile(src):
                        shutil.move(src, dst)
                        print(f"    移动文件: {item}")
                    elif os.path.isdir(src):
                        shutil.move(src, dst)
                        print(f"    移动目录: {item}")
                    processed += 1
                except Exception as e:
                    print(f"    错误: {e}")

    print("\n" + "=" * 120)
    print(f"整合完成！共处理 {processed} 个项目")
    print(f"回收站位置: {recycle_bin}")
    print("=" * 120)

if __name__ == "__main__":
    base_dir = r"d:\DeepMID-main\white_tea_library"
    problems, recycle_bin = check_three_level_dirs(base_dir)

    if problems:
        print("\n发现需要处理的问题，自动执行整合操作...")
        execute_integration(problems, recycle_bin)
    else:
        print("\n没有发现需要处理的问题")