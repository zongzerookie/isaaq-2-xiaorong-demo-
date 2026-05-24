
#由于各个消融的输出结果里面是实时打印的，包含了大量的输出信息，我只要各个epoch最终的结果，帮我写一个脚本文件，运行后分别生成各个消融的最终结果
import os

import glob
import re


def main():
    base_dir = "train_result"
    if not os.path.exists(base_dir):
        print(f"错误: 找不到文件夹 {base_dir}")
        return

    # 找到所有的消融实验文件夹
    ablation_dirs = glob.glob(os.path.join(base_dir, "文本消融_*"))

    if not ablation_dirs:
        print("没有找到任何 '文本消融_' 开头的文件夹。请检查训练是否已经开始或完成。")
        return

    print("=" * 60)
    print("🚀 开始解析训练日志，提取各 Epoch 最终结果...")
    print("=" * 60)

    for exp_dir in ablation_dirs:
        exp_name = os.path.basename(exp_dir)
        # 生成的干净报告将命名为: epoch_summary_results.txt
        summary_path = os.path.join(exp_dir, "epoch_summary_results.txt")

        summary_lines = []
        summary_lines.append(f"==================================================")
        summary_lines.append(f"【{exp_name}】 各 Epoch 训练结果精简报告")
        summary_lines.append(f"==================================================\n")

        # 遍历三个检索分支
        for solver in ["IR", "NSP", "NN"]:
            log_path = os.path.join(exp_dir, f"{solver}_training_log.txt")
            if not os.path.exists(log_path):
                continue

            summary_lines.append(f"▶ 检索分支: [{solver}]")
            summary_lines.append("-" * 40)

            with open(log_path, "r", encoding="utf-8", errors="ignore") as f:
                lines = f.readlines()

            current_epoch = "未知"
            val_count = 1  # 用于区分一个 epoch 里的 Val 集验证和 Test 集验证

            for line in lines:
                # 1. 拦截 Epoch 标识
                # 例如: [*] Ablation: no_graph | Solver: IR | Epoch: 1/4
                if "[*] Ablation:" in line and "Epoch:" in line:
                    match_epoch = re.search(r"Epoch:\s*(\d+/\d+)", line)
                    if match_epoch:
                        current_epoch = match_epoch.group(1)
                        summary_lines.append(f"  [Epoch {current_epoch}]")
                        val_count = 1  # 每个 Epoch 开始时重置计数器

                # 2. 拦截准确率和 Loss
                # 例如: 0%| | 0/50 [00:00<?, ?it/s]Val Acc: 0.7216 Loss: 0.7716
                # 正则表达式精准捕捉 "Val Acc: XXX Loss: XXX" 忽略前面的进度条乱码
                match_acc = re.search(r"(Val Acc:\s*[\d\.]+\s*Loss:\s*[\d\.]+)", line)
                if match_acc:
                    # 在底层代码中，每个 Epoch 通常跑两次 validation_ndq (先 Val 后 Test)
                    prefix = "跑分 1 (通常为 Val 集)" if val_count == 1 else "跑分 2 (通常为 Test 集)"
                    summary_lines.append(f"    - {prefix}: {match_acc.group(1)}")
                    val_count += 1

            summary_lines.append("\n")  # 留空行，开始写下一个 Solver

        # 将精简后的内容写入独立的 txt 文件
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("\n".join(summary_lines))

        print(f"✅ 已成功提取并生成: {summary_path}")

    print("\n🎉 所有消融实验的日志精简完毕！")
    print("👉 您现在可以直接去 train_result/ 相应的文件夹下打开 epoch_summary_results.txt 查阅结果了。")


if __name__ == "__main__":
    main()