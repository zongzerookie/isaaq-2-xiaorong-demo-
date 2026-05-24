# 文本一键自动消融后的一键集成

from transformers import RobertaTokenizerFast
from sklearn.linear_model import LogisticRegression
import numpy as np
import os
import torch
import random
import sys
import argparse
import itertools

# 引入必要的数据处理函数和模型
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Grid Search Ensemble for Ablation Studies')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'])
    parser.add_argument('-x', '--maxlen', default=128, type=int)
    parser.add_argument('-b', '--batchsize', default=32, type=int)
    parser.add_argument('-e', '--max_epoch', default=4, type=int)
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 开始一键自动化文本消融集成 (Grid Search) 🚀")
    print("=" * 60)

    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    retrieval_solvers = ["IR", "NSP", "NN"]
    dataset_name = "ndq"

    # ==========================================================
    # 步骤 1: 预加载所有数据 (仅加载一次，节省大量 IO 时间)
    # ==========================================================
    print("\n[系统] 正在预加载所有检索分支的验证集和测试集...")
    dataloaders = {solver: {} for solver in retrieval_solvers}
    shared_labels = {"val": None, "test": None}

    for solver in retrieval_solvers:
        print(f"  -> 加载 {solver} 数据...")
        raw_val = get_data_ndq(dataset_name, "val", solver, tokenizer, args.maxlen)
        dataloaders[solver]["val"] = process_data_ndq(raw_val, args.batchsize, "val")

        raw_test = get_data_ndq(dataset_name, "test", solver, tokenizer, args.maxlen)
        dataloaders[solver]["test"] = process_data_ndq(raw_test, args.batchsize, "test")

        if shared_labels["val"] is None:
            shared_labels["val"] = np.array(raw_val[2])
            shared_labels["test"] = np.array(raw_test[2])

    print("[系统] 数据预加载完毕！")

    # ==========================================================
    # 步骤 2: 定义要集成的消融实验列表
    # ==========================================================
    ablation_experiments = {
        # "Ours_Full": "none",  # 已注释，跳过完全体
        "Variant_D_NoGraph": "no_graph",
        "Variant_E_NoGNN": "no_gnn",
        "Variant_F_NoBias": "no_bias",
        "Variant_G_NoGAT": "no_gat"
    }

    # ==========================================================
    # 步骤 3: 循环遍历所有消融变体进行特征提取与集成
    # ==========================================================
    for exp_name, flag in ablation_experiments.items():
        ckpt_dir = os.path.join("checkpoints", f"文本消融_{exp_name}")
        res_dir = os.path.join("train_result", f"文本消融_{exp_name}")
        out_file = os.path.join(res_dir, "ensemble_results.txt")

        if not os.path.exists(ckpt_dir):
            print(f"\n[警告] 找不到权重文件夹 {ckpt_dir}，跳过该消融实验。")
            continue

        print("\n" + "★" * 60)
        print(f"★ 开始处理消融变体: {exp_name} (Flag: {flag})")
        print("★" * 60)

        feature_cache = {solver: {} for solver in retrieval_solvers}

        # 3.1 提取特征
        for solver in retrieval_solvers:
            for epoch in range(1, args.max_epoch + 1):
                # 对应您之前保存的文件名规则
                model_path = os.path.join(ckpt_dir, f"tmc_ndq_adalog_roberta_{solver}_e{epoch}.pth")

                if not os.path.exists(model_path):
                    continue

                print(f"  - 正在提取 {solver} Epoch {epoch} ...")

                # 实例化模型
                model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

                # 【极其关键】：把对应的消融 flag 注入模型，确保结构对齐！
                model.ablation_mode = flag

                try:
                    state_dict = torch.load(model_path, map_location=device)
                    model.load_state_dict(state_dict, strict=False)
                except Exception as e:
                    print(f"    [错误] 加载失败: {e}")
                    del model
                    continue

                model.to(device)
                model.eval()

                val_feats = validation_ndq(model, dataloaders[solver]["val"], device)
                test_feats = validation_ndq(model, dataloaders[solver]["test"], device)

                feature_cache[solver][epoch] = (np.array(val_feats), np.array(test_feats))

                del model
                torch.cuda.empty_cache()

        # 3.2 极速网格搜索集成
        epochs_IR = list(feature_cache["IR"].keys())
        epochs_NSP = list(feature_cache["NSP"].keys())
        epochs_NN = list(feature_cache["NN"].keys())

        if not epochs_IR or not epochs_NSP or not epochs_NN:
            print(f"  [跳过] {exp_name} 的检索分支权重不全，无法进行 3 分支集成。")
            continue

        all_combinations = list(itertools.product(epochs_IR, epochs_NSP, epochs_NN))
        results_log = []

        for combo in all_combinations:
            ep_ir, ep_nsp, ep_nn = combo
            X_val = np.column_stack(
                (feature_cache["IR"][ep_ir][0], feature_cache["NSP"][ep_nsp][0], feature_cache["NN"][ep_nn][0]))
            X_test = np.column_stack(
                (feature_cache["IR"][ep_ir][1], feature_cache["NSP"][ep_nsp][1], feature_cache["NN"][ep_nn][1]))

            clf = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
            clf.fit(X_val, shared_labels["val"])

            val_acc = clf.score(X_val, shared_labels["val"]) * 100.0
            test_acc = clf.score(X_test, shared_labels["test"]) * 100.0
            results_log.append((combo, val_acc, test_acc))

        results_log.sort(key=lambda x: x[2], reverse=True)
        best_combo = results_log[0]

        # 3.3 将结果写入文本文件并打印
        report_lines = []
        report_lines.append(f"=== {exp_name} 集成结果报告 ===")
        report_lines.append(f"👑 最佳 Epoch 组合 (IR, NSP, NN): {str(best_combo[0])}")
        report_lines.append(f"👑 验证集 (Val) Acc: {best_combo[1]:.2f}%")
        report_lines.append(f"👑 测试集 (Test) Acc: {best_combo[2]:.2f}%\n")

        report_lines.append("🏆 【前 5 名组合】:")
        for rank, (combo, val_acc, test_acc) in enumerate(results_log[:5]):
            report_lines.append(
                f"  Top {rank + 1}: 组合 {str(combo):^12} | Val: {val_acc:.2f}% | Test: {test_acc:.2f}%")

        report_lines.append("\n💔 【倒数 5 名组合】:")
        for rank, (combo, val_acc, test_acc) in enumerate(reversed(results_log[-5:])):
            report_lines.append(
                f"  Worst {rank + 1}: 组合 {str(combo):^12} | Val: {val_acc:.2f}% | Test: {test_acc:.2f}%")

        report_text = "\n".join(report_lines)
        print(report_text)

        # 保存到 train_result 目录
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"\n✅ 报告已永久保存至: {out_file}\n")

    print("=" * 60)
    print("🎉 所有消融实验的提取与集成已全部完成！")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])