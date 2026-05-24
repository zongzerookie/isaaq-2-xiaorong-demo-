#之前消融的数据高，
from transformers import RobertaTokenizerFast
import numpy as np
import os
import torch
import random
import sys
import argparse

# 引入必要的数据处理函数和模型 (完全使用您的原始策略)
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq, get_upper_bound, ensembler
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Ensemble logic for TQA NDQ Ablations (Epoch 1 Only)')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'])
    parser.add_argument('-x', '--maxlen', default=128, type=int)
    parser.add_argument('-b', '--batchsize', default=32, type=int)
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 开始文本消融集成评估 (策略: 仅使用 Epoch 1) 🚀")
    print("=" * 60)

    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    retrieval_solvers = ["IR", "NSP", "NN"]
    dataset_name = "ndq"

    # ==========================================================
    # 步骤 1: 预加载所有数据 (仅加载一次，为您节省数小时时间)
    # ==========================================================
    print("\n[系统] 正在预加载所有检索分支的验证集和测试集...")
    dataloaders = {solver: {} for solver in retrieval_solvers}
    shared_labels = {"train": None, "test": None}  # 这里 train 对应 val 集合，与您的原始脚本命名习惯一致

    for solver in retrieval_solvers:
        print(f"  -> 加载 {solver} 数据...")
        raw_val = get_data_ndq(dataset_name, "val", solver, tokenizer, args.maxlen)
        dataloaders[solver]["val"] = process_data_ndq(raw_val, args.batchsize, "val")

        raw_test = get_data_ndq(dataset_name, "test", solver, tokenizer, args.maxlen)
        dataloaders[solver]["test"] = process_data_ndq(raw_test, args.batchsize, "test")

        if shared_labels["train"] is None:
            shared_labels["train"] = raw_val[2]  # labels list index
            shared_labels["test"] = raw_test[2]

    print("[系统] 数据预加载完毕！")

    # ==========================================================
    # 步骤 2: 定义要集成的消融实验 (已剔除 Ours_Full)
    # ==========================================================
    ablation_experiments = {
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
        out_file = os.path.join(res_dir, "ensemble_e1_results.txt")

        if not os.path.exists(ckpt_dir):
            print(f"\n[警告] 找不到权重文件夹 {ckpt_dir}，跳过该消融实验。")
            continue

        print("\n" + "★" * 60)
        print(f"★ 开始处理消融变体: {exp_name} (Flag: {flag})")
        print("★" * 60)

        feats_train = []
        feats_test = []
        missing_weights = False

        # 3.1 提取特征 (固定只取 Epoch 1)
        for solver in retrieval_solvers:
            model_path = os.path.join(ckpt_dir, f"tmc_ndq_adalog_roberta_{solver}_e1.pth")

            if not os.path.exists(model_path):
                print(f"  [错误] 缺少文件: {model_path}")
                missing_weights = True
                break

            print(f"  - 正在提取 {solver} (Epoch 1) ...")

            # 实例化模型
            model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

            # 【极其关键】：注入消融 flag，确保结构与保存时完全一致！
            model.ablation_mode = flag

            try:
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"    [错误] 加载失败: {e}")
                missing_weights = True
                break

            model.to(device)
            model.eval()

            # 提取特征
            feats_train.append(validation_ndq(model, dataloaders[solver]["val"], device))
            feats_test.append(validation_ndq(model, dataloaders[solver]["test"], device))

            del model
            torch.cuda.empty_cache()

        if missing_weights:
            print(f"  [跳过] {exp_name} 因为缺少 Epoch 1 的权重文件，无法集成。")
            continue

        # 3.2 调用您的原始策略进行集成计算
        print("\n  Calculating Upper Bound...")
        upper_bound_train = get_upper_bound(feats_train, shared_labels["train"])

        print("  Running Ensemble on TEST SET...")
        res_test = ensembler(feats_train, feats_test, shared_labels["train"], shared_labels["test"])

        print("  Running Ensemble on VALIDATION SET (Sanity Check)...")
        res_val = ensembler(feats_train, feats_train, shared_labels["train"], shared_labels["train"])

        # 3.3 终端打印结果
        print(f"  Upper Bound on Validation Set: {upper_bound_train:.4f}")
        print(f"  VALIDATION ENSEMBLE ACCURACY: {res_val:.4f}")
        print(f"  FINAL TEST ENSEMBLE ACCURACY: {res_test:.4f}")

        # 3.4 写入日志文件
        report_text = (
            f"=== {exp_name} 集成结果报告 (仅基于 Epoch 1) ===\n"
            f"使用了模型权重:\n"
            f" - IR:  Epoch 1\n"
            f" - NSP: Epoch 1\n"
            f" - NN:  Epoch 1\n"
            f"--------------------------------------------------\n"
            f"Upper Bound on Validation Set: {upper_bound_train:.4f}\n"
            f"VALIDATION ENSEMBLE ACCURACY:  {res_val:.4f}\n"
            f"FINAL TEST ENSEMBLE ACCURACY:  {res_test:.4f}\n"
            f"==================================================\n"
        )

        with open(out_file, "w", encoding="utf-8") as f:
            f.write(report_text)
        print(f"\n✅ {exp_name} 结果已永久保存至: {out_file}")

    print("\n" + "=" * 60)
    print("🎉 所有消融实验的 Epoch 1 集成已全部完成！")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])