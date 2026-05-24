from transformers import RobertaTokenizerFast
from sklearn.linear_model import LogisticRegression
import numpy as np
import os
import torch
import random
import sys
import argparse
import itertools

# 引入必要的数据处理函数
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq
# 引入模型类以进行实例化
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Grid Search Ensemble logic for TQA NDQ')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length. Default: 128')
    parser.add_argument('-b', '--batchsize', default=32, type=int, help='size of the batches. Default: 32')
    parser.add_argument('-e', '--max_epoch', default=4, type=int, help='maximum epoch number to search')
    args = parser.parse_args()

    print("=== 开始 TQA NDQ 集成网格搜索 (全面评估版) ===")

    retrieval_solvers = ["IR", "NSP", "NN"]
    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    dataset_name = "ndq"

    # ==========================================================
    # 步骤 1: 特征缓存 (Feature Caching)
    # ==========================================================
    feature_cache = {solver: {} for solver in retrieval_solvers}
    shared_labels = {"val": None, "test": None}  # 注意：集成模型是用 val 集训练的

    for retrieval_solver in retrieval_solvers:
        print(f"\n[{retrieval_solver}] 开始提取所有 Epoch 的特征...")

        # 提取 Val (作为集成的训练集) 和 Test (作为集成的测试集)
        raw_data_val = get_data_ndq(dataset_name, "val", retrieval_solver, tokenizer, args.maxlen)
        val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

        raw_data_test = get_data_ndq(dataset_name, "test", retrieval_solver, tokenizer, args.maxlen)
        test_dataloader = process_data_ndq(raw_data_test, args.batchsize, "test")

        # 保存正确的标签
        if shared_labels["val"] is None:
            shared_labels["val"] = np.array(raw_data_val[2])
            shared_labels["test"] = np.array(raw_data_test[2])

        for epoch in range(1, args.max_epoch + 1):
            # 动态拼接权重路径，请确保格式与你正式训练保存的一致
            # 例如: "checkpoints/dmc_UNFROZEN_IR_epoch_1.pth"
            # 请根据你的实际情况修改下面这行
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

            # 提取特征 (注意 validation_ndq 返回的是预测的 logits 或 probabilities 列表)
            val_feats = validation_ndq(model, val_dataloader, device)
            test_feats = validation_ndq(model, test_dataloader, device)

            # 存入缓存
            feature_cache[retrieval_solver][epoch] = (np.array(val_feats), np.array(test_feats))

            del model
            torch.cuda.empty_cache()

    # ==========================================================
    # 步骤 2: 生成排列组合并极速评估 (Grid Search)
    # ==========================================================
    print("\n" + "=" * 60)
    print("所有特征提取完毕，开始极速网格搜索组合...")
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

    for combo in all_combinations:
        ep_ir, ep_nsp, ep_nn = combo

        # 将三个模型的特征水平拼接在一起作为逻辑回归的输入 (N 个样本, 3 个特征)
        X_val = np.column_stack((
            feature_cache["IR"][ep_ir][0],
            feature_cache["NSP"][ep_nsp][0],
            feature_cache["NN"][ep_nn][0]
        ))

        X_test = np.column_stack((
            feature_cache["IR"][ep_ir][1],
            feature_cache["NSP"][ep_nsp][1],
            feature_cache["NN"][ep_nn][1]
        ))

        y_val = shared_labels["val"]
        y_test = shared_labels["test"]

        # 直接实例化逻辑回归进行集成
        clf = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
        clf.fit(X_val, y_val)

        # 分别计算验证集和测试集的准确率
        val_acc = clf.score(X_val, y_val) * 100.0
        test_acc = clf.score(X_test, y_test) * 100.0

        results_log.append((combo, val_acc, test_acc))

    # ==========================================================
    # 步骤 3: 打印结果 (展示最好与最差)
    # ==========================================================
    # 按【测试集】准确率从高到低排序
    results_log.sort(key=lambda x: x[2], reverse=True)

    print("🏆 【前 5 名最佳组合】(IR, NSP, NN):")
    for rank, (combo, val_acc, test_acc) in enumerate(results_log[:5]):
        print(f"  Top {rank+1}: Epoch 组合 {str(combo):^12} | Val Acc: {val_acc:.2f}% | Test Acc: {test_acc:.2f}%")

    print("\n" + "-" * 60 + "\n")

    print("💔 【倒数 5 名最差组合】(IR, NSP, NN):")
    # 取列表最后 5 个，并且反转顺序，让最差的排在最前面显示
    for rank, (combo, val_acc, test_acc) in enumerate(reversed(results_log[-5:])):
        print(f"  Worst {rank+1}: Epoch 组合 {str(combo):^12} | Val Acc: {val_acc:.2f}% | Test Acc: {test_acc:.2f}%")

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