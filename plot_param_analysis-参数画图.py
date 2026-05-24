import numpy as np
import matplotlib.pyplot as plt
#画参数图
def main():
    print("🎨 正在使用已提取的真实实验数据直接生成图表...")

    # 1. 直接写入我们从日志中提取的真实最高准确率数据
    c_values = [0, 1, 2, 3, 4]
    c_accs = [54.62, 54.91, 54.98, 54.73, 54.40]

    l_values = [1, 2, 3, 4, 5]
    l_accs = [72.55, 72.68, 73.33, 73.27, 73.20]

    alpha_labels = ["0.01", "0.05", "0.1", "0.2", "0.5"]
    alpha_accs = [55.12, 55.23, 54.91, 54.26, 54.37]

    # 2. 开始画图
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    # --- 图 (a): c ---
    axes[0].plot(c_values, c_accs, marker='o', linestyle='-', color='#1f77b4', linewidth=2, label='D-MC Acc')
    axes[0].set_xticks(c_values)
    axes[0].set_xlabel('Context Width (c)')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('(a) Effect of Spatial Context Width')
    axes[0].grid(True, linestyle=':', alpha=0.7)
    axes[0].legend(loc='lower right')

    # --- 图 (b): L ---
    axes[1].plot(l_values, l_accs, marker='^', linestyle='-', color='#2ca02c', linewidth=2, label='Text-MC Acc')
    axes[1].set_xticks(l_values)
    axes[1].set_xlabel('Graph Transformer Layers (L)')
    axes[1].set_title('(b) Effect of Graph Layers')
    axes[1].grid(True, linestyle=':', alpha=0.7)
    axes[1].legend(loc='lower right')

    # --- 图 (c): alpha ---
    x_alpha_pos = np.arange(len(alpha_labels))
    axes[2].plot(x_alpha_pos, alpha_accs, marker='s', linestyle='-', color='#ff7f0e', linewidth=2, label='D-MC Acc')
    axes[2].set_xticks(x_alpha_pos)
    axes[2].set_xticklabels(alpha_labels)
    axes[2].set_xlabel(r'Visual Fusion Residual Weight ($\alpha$)')
    axes[2].set_title(r'(c) Effect of Residual Weight $\alpha$')
    axes[2].grid(True, linestyle=':', alpha=0.7)
    axes[2].legend(loc='lower right')

    # 3. 优化排版并保存
    plt.tight_layout()
    plt.savefig('parameter_analysis_final.pdf', dpi=300, bbox_inches='tight')
    print("✅ 完美！图表生成完毕！已保存为 parameter_analysis_final.pdf")
    plt.show()

if __name__ == "__main__":
    main()