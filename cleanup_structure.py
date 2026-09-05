#!/usr/bin/env python3
import os
import shutil

def cleanup_directory_structure(base_dir):
    """清理和重构目录结构，消除套娃冲突"""
    print("开始清理和重构目录结构...")
    print("=" * 100)

    processed_count = 0
    cleaned_count = 0

    # 遍历所有三级目录
    for root, dirs, files in os.walk(base_dir):
        # 检查是否是三级目录（包含产地_平行样）
        if root.count(os.sep) == base_dir.count(os.sep) + 2:
            # 查找该目录下的数字文件夹
            numeric_folders = [d for d in dirs if d.startswith(tuple('0123456789'))]

            # 查找散落的Bruker文件和pdata文件夹
            has_scattered_files = any(f in ['fid', 'acqu', 'acqus', 'pdata'] for f in files + dirs)

            if numeric_folders and has_scattered_files:
                print(f"\n发现冲突目录: {root}")
                print(f"  数字文件夹: {numeric_folders}")
                print(f"  散落文件: {[f for f in files + dirs if f in ['fid', 'acqu', 'pdata']]}")

                # 删除散落的冗余文件和pdata文件夹
                for item in files + dirs:
                    if item in ['fid', 'acqu', 'acqus', 'pulseprogram', 'specpar', 'shimvalues',
                               'audita.txt', 'format.temp', 'scon2', 'uxnmr.info', 'uxnmr.par', 'pdata']:
                        item_path = os.path.join(root, item)
                        try:
                            if os.path.isfile(item_path):
                                os.remove(item_path)
                                print(f"    删除文件: {item}")
                            elif os.path.isdir(item_path):
                                shutil.rmtree(item_path)
                                print(f"    删除目录: {item}")
                            cleaned_count += 1
                        except Exception as e:
                            print(f"    删除失败 {item}: {e}")

            processed_count += 1

    print("\n" + "=" * 100)
    print(f"处理完成！共处理 {processed_count} 个三级目录，清理 {cleaned_count} 个冗余文件和目录")

    # 验证清理结果
    print("\n验证清理结果：")
    for root, dirs, files in os.walk(base_dir):
        if root.count(os.sep) == base_dir.count(os.sep) + 2:
            numeric_folders = [d for d in dirs if d.startswith(tuple('0123456789'))]
            bruker_files = [f for f in files if f in ['fid', 'acqu', 'acqus', 'pdata']]

            if bruker_files:
                print(f"  仍有散落文件: {root} -> {bruker_files}")
            elif not numeric_folders:
                print(f"  无实验数据: {root}")

if __name__ == "__main__":
    base_dir = r"d:\DeepMID-main\white_tea_library"
    cleanup_directory_structure(base_dir)