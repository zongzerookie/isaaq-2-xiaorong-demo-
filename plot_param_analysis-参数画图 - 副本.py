import numpy as np
import matplotlib.pyplot as plt


def main():
    print("🎨 正在使用已提取的真实实验数据直接生成图表...")

    # 1. 直接写入我们从日志中提取的真实最高准确率数据
    c_values = [0, 1, 2, 3, 4]
    c_accs = [54.62, 54.91, 54.98, 54.73, 54.40]

    l_values = [1, 2, 3, 4, 5]
    l_accs = [72.55, 72.68, 73.33, 73.27, 73.20]

    alpha_labels = ["0.01", "0.05", "0.1", "0.2", "0.5"]
    alpha_accs = [55.12, 55.23, 54.91, 54.26, 54.37]

    # 统一设置全局字体
    plt.rcParams.update({'font.size': 12, 'font.family': 'serif'})

    # ==========================================
    # --- 图 (a): c (Context Width) ---
    # ==========================================
    plt.figure(figsize=(5, 4.5))
    plt.plot(c_values, c_accs, marker='o', linestyle='-', color='#1f77b4', linewidth=2, label='D-MC Acc')
    plt.xticks(c_values)
    plt.xlabel('Context Width (c)')
    plt.ylabel('Accuracy (%)')
    plt.title('(a) Effect of Spatial Context Width')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('parameter_analysis_a_c.jpg', dpi=300, bbox_inches='tight')
    plt.close()  # 关闭当前图形，避免和下一张图重叠

    # ==========================================
    # --- 图 (b): L (Graph Layers) ---
    # ==========================================
    plt.figure(figsize=(5, 4.5))
    plt.plot(l_values, l_accs, marker='^', linestyle='-', color='#2ca02c', linewidth=2, label='Text-MC Acc')
    plt.xticks(l_values)
    plt.xlabel('Graph Transformer Layers (L)')
    plt.ylabel('Accuracy (%)')  # 为单张图补全 Y 轴标签
    plt.title('(b) Effect of Graph Layers')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('parameter_analysis_b_L.jpg', dpi=300, bbox_inches='tight')
    plt.close()

    # ==========================================
    # --- 图 (c): alpha (Residual Weight) ---
    # ==========================================
    plt.figure(figsize=(5, 4.5))
    x_alpha_pos = np.arange(len(alpha_labels))
    plt.plot(x_alpha_pos, alpha_accs, marker='s', linestyle='-', color='#ff7f0e', linewidth=2, label='D-MC Acc')
    plt.xticks(x_alpha_pos, alpha_labels)
    plt.xlabel(r'Visual Fusion Residual Weight ($\alpha$)')
    plt.ylabel('Accuracy (%)')  # 为单张图补全 Y 轴标签
    plt.title(r'(c) Effect of Residual Weight $\alpha$')
    plt.grid(True, linestyle=':', alpha=0.7)
    plt.legend(loc='lower right')

    plt.tight_layout()
    plt.savefig('parameter_analysis_c_alpha.jpg', dpi=300, bbox_inches='tight')
    plt.close()

    print("✅ 完美！图表生成完毕！已分别保存为 3 个 .jpg 文件：")
    print("   1. parameter_analysis_a_c.jpg")
    print("   2. parameter_analysis_b_L.jpg")
    print("   3. parameter_analysis_c_alpha.jpg")


if __name__ == "__main__":
    main()