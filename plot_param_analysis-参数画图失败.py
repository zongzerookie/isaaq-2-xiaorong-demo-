import os
import re
import glob
import numpy as np
import matplotlib.pyplot as plt


def extract_acc_from_folder(folder_path):
    """读取文件夹中所有 txt 日志，提取最高的 Val Acc 的平均值"""
    log_files = glob.glob(os.path.join(folder_path, "*.txt"))
    if not log_files:
        return 0.0

    accuracies = []
    # 遍历 IR, NSP, NN 三个日志
    for log_file in log_files:
        with open(log_file, 'r', encoding='utf-8', errors='ignore') as f:
            content = f.read()
            # 用正则提取日志中所有的 "Val Acc: 0.xxxx"
            matches = re.findall(r"Val Acc:\s+([0-9]+\.[0-9]+)", content)
            if matches:
                # 提取最高分并转为百分比
                max_acc = max([float(m) for m in matches]) * 100
                accuracies.append(max_acc)

    # 返回三者(IR,NSP,NN)的平均准确率
    return np.mean(accuracies) if accuracies else 0.0


def main():
    base_dir = "train_result"

    # 定义我们要提取的参数列表
    c_values = ["0", "1", "2", "3", "4"]
    alpha_values = ["0.01", "0.05", "0.1", "0.2", "0.5"]
    l_values = ["1", "2", "3", "4", "5"]

    # 1. 自动读取数据
    print("🔍 正在从日志中提取参数分析数据...")
    c_accs = [extract_acc_from_folder(os.path.join(base_dir, f"ParamAnalysis_C_{v}")) for v in c_values]
    alpha_accs = [extract_acc_from_folder(os.path.join(base_dir, f"ParamAnalysis_Alpha_{v}")) for v in alpha_values]
    l_accs = [extract_acc_from_folder(os.path.join(base_dir, f"ParamAnalysis_L_{v}")) for v in l_values]

    # 2. 开始画图
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # --- 图 (a): c ---
    axes[0].plot([int(v) for v in c_values], c_accs, marker='o', linestyle='-', color='#1f77b4', linewidth=2,
                 label='D-MC Acc')
    axes[0].set_xticks([int(v) for v in c_values])
    axes[0].set_xlabel('Context Width (c)')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('(a) Effect of Spatial Context Width')
    axes[0].grid(True, linestyle=':', alpha=0.7)
    axes[0].legend(loc='lower right')

    # --- 图 (b): L ---
    axes[1].plot([int(v) for v in l_values], l_accs, marker='^', linestyle='-', color='#2ca02c', linewidth=2,
                 label='Text-MC Acc')
    axes[1].set_xticks([int(v) for v in l_values])
    axes[1].set_xlabel('Graph Transformer Layers (L)')
    axes[1].set_title('(b) Effect of Graph Layers')
    axes[1].grid(True, linestyle=':', alpha=0.7)
    axes[1].legend(loc='lower right')

    # --- 图 (c): alpha ---
    x_alpha_pos = np.arange(len(alpha_values))
    axes[2].plot(x_alpha_pos, alpha_accs, marker='s', linestyle='-', color='#ff7f0e', linewidth=2, label='D-MC Acc')
    axes[2].set_xticks(x_alpha_pos)
    axes[2].set_xticklabels(alpha_values)
    axes[2].set_xlabel(r'Visual Fusion Residual Weight ($\alpha$)')
    axes[2].set_title(r'(c) Effect of Residual Weight $\alpha$')
    axes[2].grid(True, linestyle=':', alpha=0.7)
    axes[2].legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('parameter_analysis_final.pdf', dpi=300, bbox_inches='tight')
    print("✅ 图表生成完毕！已保存为 parameter_analysis_final.pdf")
    plt.show()


if __name__ == "__main__":
    main()