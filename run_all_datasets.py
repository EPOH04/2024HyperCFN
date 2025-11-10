#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量运行THCL模型在所有数据集上的脚本
使用方法：
    python run_all_datasets.py --gpu 0
    python run_all_datasets.py --gpu 1 --start 2 --end 4
"""

import subprocess
import argparse
import os
import time
from datetime import datetime

def run_dataset(gpu_id, dataset_name):
    """运行单个数据集"""
    print(f"="*60)
    print(f"开始运行数据集: {dataset_name}")
    print(f"GPU ID: {gpu_id}")
    print(f"开始时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"="*60)
    
    cmd = [
        "python", "main.py",
        "--gpu_id", str(gpu_id),
        "--dataset", dataset_name
    ]
    
    try:
        # 运行命令并实时输出
        process = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1
        )
        
        # 实时输出日志
        for line in iter(process.stdout.readline, ''):
            print(line.rstrip())
        
        process.wait()
        
        if process.returncode == 0:
            print(f"✅ {dataset_name} 运行完成")
            return True
        else:
            print(f"❌ {dataset_name} 运行失败")
            return False
            
    except Exception as e:
        print(f"❌ 运行 {dataset_name} 时发生错误: {e}")
        return False
    finally:
        if 'process' in locals():
            process.stdout.close()

def main():
    # 定义所有数据集
    datasets = [
        "dblp_co_II",
        "dblp_co_I", 
        "citation_co_I",
        "citation_co_II",
        "acm_co_I",
        "acm_co_II"
    ]
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='批量运行THCL模型在所有数据集上')
    parser.add_argument('--gpu', type=int, default=0, help='使用的GPU ID (默认: 0)')
    parser.add_argument('--start', type=int, default=1, help='开始的数据集序号 (1-6, 默认: 1)')
    parser.add_argument('--end', type=int, default=6, help='结束的数据集序号 (1-6, 默认: 6)')
    parser.add_argument('--delay', type=int, default=5, help='数据集之间的延迟时间(秒, 默认: 5)')
    
    args = parser.parse_args()
    
    # 验证参数
    if args.start < 1 or args.start > 6:
        print("❌ start参数必须在1-6之间")
        return
    if args.end < 1 or args.end > 6:
        print("❌ end参数必须在1-6之间")
        return
    if args.start > args.end:
        print("❌ start参数不能大于end参数")
        return
    
    # 选择要运行的数据集
    selected_datasets = datasets[args.start-1:args.end]
    
    print("🚀 开始批量运行THCL模型")
    print(f"📊 数据集列表: {selected_datasets}")
    print(f"🎮 GPU ID: {args.gpu}")
    print(f"⏱️  延迟时间: {args.delay}秒")
    print()
    
    # 创建结果目录
    os.makedirs("./result", exist_ok=True)
    
    # 运行所有选中的数据集
    success_count = 0
    total_count = len(selected_datasets)
    
    for i, dataset in enumerate(selected_datasets, 1):
        print(f"📈 进度: {i}/{total_count}")
        
        success = run_dataset(args.gpu, dataset)
        if success:
            success_count += 1
        
        # 数据集之间添加延迟
        if i < total_count:
            print(f"⏳ 等待 {args.delay} 秒后运行下一个数据集...")
            time.sleep(args.delay)
            print()
    
    # 总结
    print("="*60)
    print("🎉 批量运行完成!")
    print(f"✅ 成功: {success_count}/{total_count}")
    print(f"📁 结果保存在: ./result/ 目录下")
    print(f"完成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)

if __name__ == "__main__":
    main()