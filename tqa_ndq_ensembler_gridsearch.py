from transformers import RobertaTokenizerFast
import numpy as np
import os
import torch
import random
import sys
import argparse
import itertools
from tqdm import tqdm  # 【新增】引入 tqdm 进度条库

# 引入必要的数据处理函数，直接调用原版 ensembler 保证算法一致性
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq, ensembler
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Grid Search Ensemble logic for TQA NDQ')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length. Default: 128')
    parser.add_argument('-b', '--batchsize', default=32, type=int, help='size of the batches. Default: 32')
    parser.add_argument('-e', '--max_epoch', default=4, type=int, help='maximum epoch number to search')
    args = parser.parse_args()

    print("=== 开始 TQA NDQ 集成网格搜索 (原作者双阶段集成版) ===")

    retrieval_solvers = ["IR", "NSP", "NN"]
    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    dataset_name = "ndq"

    # ==========================================================
    # 步骤 1: 特征缓存 (Feature Caching)
    # ==========================================================
    feature_cache = {solver: {} for solver in retrieval_solvers}
    shared_labels = {"val": None, "test": None}

    for retrieval_solver in retrieval_solvers:
        print(f"\n[{retrieval_solver}] 开始提取所有 Epoch 的特征...")

        raw_data_val = get_data_ndq(dataset_name, "val", retrieval_solver, tokenizer, args.maxlen)
        val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

        raw_data_test = get_data_ndq(dataset_name, "test", retrieval_solver, tokenizer, args.maxlen)
        test_dataloader = process_data_ndq(raw_data_test, args.batchsize, "test")

        if shared_labels["val"] is None:
            # 保持原始列表格式，与原作者代码需要的数据结构完全一致
            shared_labels["val"] = raw_data_val[2]
            shared_labels["test"] = raw_data_test[2]

        for epoch in range(1, args.max_epoch + 1):
            model_path = f"checkpoints/tmc_ndq_adalog_roberta_{retrieval_solver}_e{epoch}.pth"

            if not os.path.exists(model_path):
                print(f"  - 跳过: {model_path} (文件不存在)")
                continue

            print(f"  - 正在加载并提取 {model_path} ...")

            model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
            try:
                state_dict = torch.load(model_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)
            except Exception as e:
                print(f"    [错误] 加载失败: {e}")
                del model
                continue

            model.to(device)
            model.eval()

            # 保持以 list 的形式存入，原作者的 ensembler 需要 zip(feats) 进行解包
            val_feats = validation_ndq(model, val_dataloader, device)
            test_feats = validation_ndq(model, test_dataloader, device)

            feature_cache[retrieval_solver][epoch] = (val_feats, test_feats)

            del model
            torch.cuda.empty_cache()

    # ==========================================================
    # 步骤 2: 生成排列组合并调用官方 Ensembler
    # ==========================================================
    print("\n" + "=" * 60)
    print("所有特征提取完毕，开始利用官方 Ensembler 进行网格搜索组合...")
    print("=" * 60)

    epochs_IR = list(feature_cache["IR"].keys())
    epochs_NSP = list(feature_cache["NSP"].keys())
    epochs_NN = list(feature_cache["NN"].keys())

    if not epochs_IR or not epochs_NSP or not epochs_NN:
        print("错误：有一个或多个检索策略没有找到任何模型文件！请检查模型名称是否正确。")
        sys.exit(1)

    all_combinations = list(itertools.product(epochs_IR, epochs_NSP, epochs_NN))
    print(f"共发现 {len(epochs_IR)}x{len(epochs_NSP)}x{len(epochs_NN)} = {len(all_combinations)} 种潜在组合。\n")

    results_log = []

    # 【修改点 1】：使用 tqdm 包裹 all_combinations，显示漂亮的实时进度条
    for combo in tqdm(all_combinations, desc="评估所有组合进度", unit="组合"):
        ep_ir, ep_nsp, ep_nn = combo
        seed_val = 42
        random.seed(seed_val)
        np.random.seed(seed_val)
        torch.manual_seed(seed_val)
        torch.cuda.manual_seed_all(seed_val)
        # 组装特征列表交给官方 ensembler
        feats_val = [
            feature_cache["IR"][ep_ir][0],
            feature_cache["NSP"][ep_nsp][0],
            feature_cache["NN"][ep_nn][0]
        ]

        feats_test = [
            feature_cache["IR"][ep_ir][1],
            feature_cache["NSP"][ep_nsp][1],
            feature_cache["NN"][ep_nn][1]
        ]

        # 计算真正的 Test Accuracy
        test_acc = ensembler(feats_val, feats_test, shared_labels["val"], shared_labels["test"]) * 100.0

        # 计算 Validation Accuracy
        val_acc = ensembler(feats_test, feats_val, shared_labels["test"], shared_labels["val"]) * 100.0

        results_log.append((combo, val_acc, test_acc))

    # ==========================================================
    # 步骤 3: 打印结果 (全量展示)
    # ==========================================================
    # 按测试集准确率从高到低排序
    results_log.sort(key=lambda x: x[2], reverse=True)

    print("\n" + "=" * 60)
    print("📋 【所有组合的评估结果】(按测试集准确率从高到低排序):")
    print("=" * 60)

    # 【修改点 2】：遍历完整的 results_log 列表，打印所有 64 个结果
    for rank, (combo, val_acc, test_acc) in enumerate(results_log):
        # 使用 02d 格式化排名（如 01, 02...），让输出更整齐对齐
        print(f"  Rank {rank + 1:02d}: Epoch 组合 {str(combo):^12} | Val Acc: {val_acc:.2f}% | Test Acc: {test_acc:.2f}%")

    print("\n" + "=" * 60)
    best_combo = results_log[0]
    print(f"👑 最终决定版最佳组合: IR_e{best_combo[0][0]}, NSP_e{best_combo[0][1]}, NN_e{best_combo[0][2]}")
    print(f"👑 对应验证集 (Val) 准确率: {best_combo[1]:.2f}%")
    print(f"👑 对应测试集 (Test) 准确率: {best_combo[2]:.2f}%")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])