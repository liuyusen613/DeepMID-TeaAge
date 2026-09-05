#!/usr/bin/env python3
import os
import shutil

def cleanup_scattered_files(base_dir):
    """删除三级目录下散落的Bruker文件，这些是冗余的"""
    print("开始清理散落的Bruker文件...")
    print("=" * 100)

    deleted_count = 0
    total_size = 0

    # Bruker文件类型列表
    bruker_items = [
        'fid', 'acqu', 'acqus', 'pulseprogram', 'specpar', 'shimvalues',
        'audita.txt', 'format.temp', 'scon2', 'uxnmr.info', 'uxnmr.par', 'pdata'
    ]

    # 遍历所有三级目录
    for root, dirs, files in os.walk(base_dir):
        # 检查是否是三级目录（包含产地_平行样）
        if root.count(os.sep) == base_dir.count(os.sep) + 2:
            # 检查该目录是否有数字文件夹
            numeric_folders = [d for d in dirs if d.startswith(tuple('0123456789'))]

            if numeric_folders:
                print(f"\n处理目录: {root}")
                print(f"  发现数字文件夹: {numeric_folders}")

                # 删除散落的Bruker文件和目录
                for item in bruker_items:
                    item_path = os.path.join(root, item)
                    if os.path.exists(item_path):
                        try:
                            if os.path.isfile(item_path):
                                file_size = os.path.getsize(item_path)
                                os.remove(item_path)
                                print(f"  删除文件: {item} ({file_size} bytes)")
                                deleted_count += 1
                                total_size += file_size
                            elif os.path.isdir(item_path):
                                dir_size = sum(os.path.getsize(os.path.join(dirpath, f))
                                             for dirpath, _, filenames in os.walk(item_path)
                                             for f in filenames)
                                shutil.rmtree(item_path)
                                print(f"  删除目录: {item} ({dir_size} bytes)")
                                deleted_count += 1
                                total_size += dir_size
                        except Exception as e:
                            print(f"  删除失败 {item}: {e}")

    print("\n" + "=" * 100)
    print(f"清理完成！共删除 {deleted_count} 个冗余文件和目录")
    print(f"释放空间: {total_size / (1024*1024):.2f} MB")

if __name__ == "__main__":
    base_dir = r"d:\DeepMID-main\white_tea_library"
    cleanup_scattered_files(base_dir)