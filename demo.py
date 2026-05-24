import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import matplotlib.colors as mcolors
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np
from PIL import Image
import textwrap

# ==========================================
# 全局学术字体设置
# ==========================================
plt.rcParams.update({
    'font.family': 'serif',
    'font.serif': ['Times New Roman'],
    'font.size': 10,
    'axes.titlesize': 11,
})


def draw_moca_style_table(data_list, save_path="qualitative_analysis_moca_style.pdf"):
    """
    生成 MOCA 风格的案例分析图，带分色背景块
    """
    num_cases = len(data_list)
    # 创建画布
    fig, axes = plt.subplots(num_cases, 4, figsize=(18, 11),
                             gridspec_kw={'width_ratios': [1.1, 1.3, 1.1, 1.3]})

    # 定义 MOCA 风格的浅色系背景 (浅蓝, 浅灰, 浅绿, 浅红等)
    # 也可以根据列来分色：Context(灰), Diagram(白), Attention(蓝), Preds(白)
    column_colors = ['#f2f2f2', '#ffffff', '#e6f3ff', '#ffffff']
    header_color = '#4472c4'  # 表头深蓝色

    col_titles = ["Context", "Question & Diagram", "Ours: Attention Map", "Model Predictions"]

    for row in range(num_cases):
        data = data_list[row]
        for col in range(4):
            ax = axes[row, col]

            # 1. 绘制背景色块 (关键改进)
            # 在每个 subplot 的底层放一个矩形
            rect = patches.Rectangle((0, 0), 1, 1, transform=ax.transAxes,
                                     color=column_colors[col], zorder=-1, alpha=0.5)
            fig.add_artist(rect)

            ax.axis('off')

            # 2. 绘制表头背景 (仅第一行)
            if row == 0:
                # 在标题上方绘制一个深色矩形条
                header_rect = patches.Rectangle((0, 1.1), 1, 0.15, transform=ax.transAxes,
                                                color=header_color, clip_on=False, zorder=0)
                ax.add_patch(header_rect)
                ax.text(0.5, 1.175, col_titles[col], transform=ax.transAxes,
                        ha='center', va='center', color='white', fontweight='bold', fontsize=12)

            # --- 以下为各列内容的渲染逻辑 ---
            if col == 0:  # Context
                # 限制 Context 长度，保持美观
                short_context = data['context'][:280] + "..." if len(data['context']) > 280 else data['context']
                wrapped = textwrap.fill(short_context, width=42)
                ax.text(0.05, 0.9, wrapped, va='top', transform=ax.transAxes, linespacing=1.5)

            elif col == 1:  # Diagram
                # 绘制问题
                q_wrapped = textwrap.fill("Q: " + data['question'], width=45)
                ax.text(0.0, 1.02, q_wrapped, fontweight='bold', color='darkred', va='bottom', transform=ax.transAxes)
                # 绘制图片
                img = Image.open(data['image_path']).convert("RGB")
                ax_img = ax.inset_axes([0.05, 0.25, 0.9, 0.7])
                ax_img.imshow(img)
                ax_img.axis('off')
                # 绘制选项
                choices = "\n".join([f"{k}: {v}" for k, v in data['choices'].items()])
                ax.text(0.05, 0.2, choices, va='top', fontsize=9, transform=ax.transAxes,
                        bbox=dict(facecolor='white', alpha=0.6, edgecolor='none', boxstyle='round,pad=0.5'))

            elif col == 2:  # Attention
                img = Image.open(data['image_path']).convert("RGB")
                ax_at = ax.inset_axes([0.05, 0.1, 0.85, 0.85])
                ax_at.imshow(img)
                ax_at.axis('off')
                # ... (这里可以加入你之前的画框逻辑) ...

            elif col == 3:  # Predictions
                # 绘制概率对比图
                labels = ['A', 'B', 'C', 'D']
                y = np.arange(len(labels))
                ax_sub = ax.inset_axes([0.15, 0.2, 0.75, 0.6])
                ax_sub.barh(y - 0.2, data['prob_text'], 0.4, label='Text', color='#ff7f0e', alpha=0.8)
                ax_sub.barh(y + 0.2, data['prob_ours'], 0.4, label='Ours', color='#1f77b4', alpha=0.9)
                ax_sub.set_yticks(y)
                ax_sub.set_yticklabels(labels)
                ax_sub.set_xlim(0, 1.1)
                ax_sub.spines['top'].set_visible(False)
                ax_sub.spines['right'].set_visible(False)
                # 标注正确答案
                correct_idx = labels.index(data['correct_answer'])
                ax_sub.text(data['prob_ours'][correct_idx] + 0.05, correct_idx + 0.2, '✓', color='green',
                            fontweight='bold')

    plt.subplots_adjust(wspace=0.1, hspace=0.25)
    plt.savefig(save_path, bbox_inches='tight', dpi=300)
    print(f"✅ MOCA 风格表格已生成: {save_path}")


# ================= 数据准备 (示例) =================
test_data = [
    {
        'context': "Seismic waves are energy waves caused by breaking rock. P-waves are compressional and travel fastest. S-waves are shear waves that move particles perpendicularly...",
        'question': "What type of wave is represented by the diagram?",
        'image_path': 'seismic_waves_11695.jpg',
        'choices': {'A': 'P-wave', 'B': 'S-wave', 'C': 'Surface', 'D': 'Rayleigh'},
        'correct_answer': 'B',
        'prob_text': [0.1, 0.2, 0.5, 0.2],
        'prob_ours': [0.05, 0.85, 0.05, 0.05]
    },
    # ... 你可以继续添加另外两个案例
]

# draw_moca_style_table(test_data)