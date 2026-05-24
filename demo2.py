import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
from PIL import Image
import textwrap
#zidonghua自动化生成案例表格

def draw_case_study_figure(data, save_path="case_study_1.pdf"):
    """
    生成用于论文的 1x4 四列案例分析图
    """
    # 设置学术风格字体
    plt.rcParams.update({'font.size': 10, 'font.family': 'sans-serif'})

    # 创建 1行4列 的画布 (Width: 16, Height: 4.5)
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5), gridspec_kw={'width_ratios': [1.2, 1, 1, 1]})

    # ==========================================
    # 第一列：文本上下文与问题
    # ==========================================
    ax_text = axes[0]
    ax_text.axis('off')  # 关闭坐标轴
    ax_text.set_title("Context & Question", fontweight='bold')

    # 自动换行处理
    wrapped_context = textwrap.fill(data['context'], width=45)
    wrapped_question = textwrap.fill(data['question'], width=45)

    # 绘制文本 (Context 为普通字体，Question 为加粗和特殊颜色以示高亮)
    ax_text.text(0.0, 0.9, "Context:", fontweight='bold', fontsize=11, transform=ax_text.transAxes)
    ax_text.text(0.0, 0.5, wrapped_context, fontsize=10, verticalalignment='top', transform=ax_text.transAxes)

    ax_text.text(0.0, 0.4, "Question:", fontweight='bold', color='darkred', fontsize=11, transform=ax_text.transAxes)
    ax_text.text(0.0, 0.3, wrapped_question, fontsize=10, fontweight='bold', verticalalignment='top',
                 transform=ax_text.transAxes)

    # ==========================================
    # 第二列：原始图片与选项
    # ==========================================
    ax_img = axes[1]
    ax_img.axis('off')
    ax_img.set_title("Image & Choices", fontweight='bold')

    # 加载原图
    img = Image.open(data['image_path']).convert("RGB")
    ax_img.imshow(img)

    # 在图片下方绘制选项
    choices_text = "\n".join([f"{k}: {v}" for k, v in data['choices'].items()])
    ax_img.text(0.0, -0.15, choices_text, fontsize=10, transform=ax_img.transAxes,
                bbox=dict(facecolor='lightgray', alpha=0.3, edgecolor='none', boxstyle='round,pad=0.5'))

    # ==========================================
    # 第三列：模型预测概率对比 (条形图)
    # ==========================================
    ax_pred = axes[2]
    ax_pred.set_title("Model Predictions", fontweight='bold')

    labels = ['A', 'B', 'C', 'D']
    y = np.arange(len(labels))
    height = 0.35

    # 画两条水平柱状图进行对比
    ax_pred.barh(y - height / 2, data['prob_baseline'], height, label='w/o Visual', color='#d62728', alpha=0.7)
    ax_pred.barh(y + height / 2, data['prob_ours'], height, label='Ours (Full)', color='#1f77b4')

    ax_pred.set_yticks(y)
    ax_pred.set_yticklabels(labels)
    ax_pred.set_xlim(0, 1.0)
    ax_pred.set_xlabel('Probability')
    ax_pred.legend(loc='lower right', fontsize=9)
    # 标注正确答案
    correct_idx = labels.index(data['correct_answer'])
    ax_pred.text(1.05, y[correct_idx], '✓', color='green', fontsize=16, fontweight='bold', verticalalignment='center')
    ax_pred.spines['top'].set_visible(False)
    ax_pred.spines['right'].set_visible(False)

    # ==========================================
    # 第四列：视觉对象注意力可视化 (Object Attention)
    # ==========================================
    ax_attn = axes[3]
    ax_attn.axis('off')
    ax_attn.set_title("Ours: Object Attention", fontweight='bold')
    ax_attn.imshow(img)

    # 根据 Attention Score 画出 Bounding Box
    max_score = max(data['attention_scores'])
    for bbox, score in zip(data['bboxes'], data['attention_scores']):
        if score < 0.05: continue  # 过滤掉注意力极低的无关对象

        x1, y1, x2, y2 = bbox
        width = x2 - x1
        height_box = y2 - y1

        # 权重越高，框越红、越粗
        normalized_score = score / max_score
        color = (1.0, 0.0, 0.0, normalized_score)  # RGBA，透明度由注意力分数决定
        linewidth = 1 + 3 * normalized_score

        rect = patches.Rectangle((x1, y1), width, height_box, linewidth=linewidth,
                                 edgecolor='red', facecolor=color, alpha=0.4)
        ax_attn.add_patch(rect)

        # 可选：在框旁边标出具体的 Score 数值
        ax_attn.text(x1, y1 - 5, f"{score:.2f}", color='red', fontsize=8, fontweight='bold',
                     bbox=dict(facecolor='white', alpha=0.7, edgecolor='none', pad=0.1))

    # ==========================================
    # 排版优化与保存
    # ==========================================
    plt.tight_layout()
    # 保存为 PDF (论文要求的矢量图)
    plt.savefig(save_path, format='pdf', dpi=300, bbox_inches='tight')
    plt.show()


# ================= 测试执行 =================
if __name__ == "__main__":
    # 这是你跑完模型后收集到的真实数据（这里用假数据做示例）
    # 请先随便放一张图片（比如 test.jpg）在当前目录测试运行
    dummy_data = {
        'context': "The water cycle describes how water evaporates from the surface of the earth, rises into the atmosphere, cools and condenses into rain or snow in clouds, and falls again to the surface as precipitation.",
        'question': "Based on the diagram and text, what process directly causes the water to rise into the atmosphere?",
        # 'image_path': r'D:\代码\ISAAQ-预训练-2\tqa_train_val_test\train\abc_question_images\aquifers_16962.png',  # <--- 请替换为你电脑里随便一张图片的路径
        'image_path': r'D:\代码\ISAAQ-预训练-2\tqa_train_val_test\train\abc_question_images\faults_11736.png',
        'choices': {'A': 'Precipitation', 'B': 'Evaporation', 'C': 'Condensation', 'D': 'Collection'},
        'correct_answer': 'B',
        'prob_baseline': [0.1, 0.25, 0.6, 0.05],  # Baseline 选错了 C
        'prob_ours': [0.05, 0.82, 0.1, 0.03],  # Ours 自信地选了正确的 B

        # 模型注意到的视觉对象框 [x_min, y_min, x_max, y_max] 和 对应的权重
        'bboxes': [[50, 50, 150, 150], [200, 100, 250, 200], [10, 10, 30, 30]],
        'attention_scores': [0.75, 0.20, 0.01]
    }

    # 你可以自己用画图软件画一个红框测试，或者找一张示例图运行
    draw_case_study_figure(dummy_data, "qualitative_result.pdf")
    print("运行此代码前，请确保 dummy_data 中的 image_path 指向了一张真实存在的图片！")