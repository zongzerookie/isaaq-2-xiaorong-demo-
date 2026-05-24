import argparse
import os
import sys
import random
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from transformers import RobertaTokenizerFast

# 引入必要的数据处理函数
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='TQA NDQ Ensembler (Scikit-Learn 单层多分类极速版)')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length. Default: 128')
    parser.add_argument('-b', '--batchsize', default=32, type=int, help='size of the batches. Default: 32')

    # 【核心修改】：直接将最佳组合 (IR_e3, NSP_e4, NN_e1) 的路径写死为默认值
    parser.add_argument('-p', '--pretrainingslist', nargs='+',
                        default=[
                            "checkpoints/tmc_ndq_adalog_roberta_IR_e3.pth",
                            "checkpoints/tmc_ndq_adalog_roberta_NSP_e4.pth",
                            "checkpoints/tmc_ndq_adalog_roberta_NN_e1.pth"
                        ],
                        help='List of paths to the models to ensemble')
    args = parser.parse_args()

    print("=== TQA NDQ 极速集成评估启动 ===")
    print(f"当前加载的模型组合: \n{chr(10).join(args.pretrainingslist)}\n")

    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    device = torch.device("cuda" if args.device == "gpu" else "cpu")
    dataset_name = "ndq"

    feats_val_list = []
    feats_test_list = []
    shared_labels_val = None
    shared_labels_test = None

    # ==========================================================
    # 步骤 1: 依次提取每个模型的特征 (Feature Extraction)
    # ==========================================================
    for model_path in args.pretrainingslist:
        # 通过文件名自动判断这是哪个检索分支的模型
        if "IR" in model_path:
            retrieval_solver = "IR"
        elif "NSP" in model_path:
            retrieval_solver = "NSP"
        elif "NN" in model_path:
            retrieval_solver = "NN"
        else:
            print(f"[错误] 无法从文件名识别检索分支 (IR/NSP/NN): {model_path}")
            sys.exit(1)

        print(f"----------------------------------------------------")
        print(f"[*] 正在处理: {retrieval_solver} 分支")

        raw_data_val = get_data_ndq(dataset_name, "val", retrieval_solver, tokenizer, args.maxlen)
        val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

        raw_data_test = get_data_ndq(dataset_name, "test", retrieval_solver, tokenizer, args.maxlen)
        test_dataloader = process_data_ndq(raw_data_test, args.batchsize, "test")

        if shared_labels_val is None:
            shared_labels_val = np.array(raw_data_val[2])
            shared_labels_test = np.array(raw_data_test[2])

        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
        try:
            state_dict = torch.load(model_path, map_location=device)
            model.load_state_dict(state_dict, strict=False)
            print(f"  - 权重 {model_path} 加载成功.")
        except Exception as e:
            print(f"  - [错误] 加载失败: {e}")
            sys.exit(1)

        model.to(device)
        model.eval()

        print(f"  - 正在提取 {retrieval_solver} 的验证集 (VAL) 特征...")
        val_feats = validation_ndq(model, val_dataloader, device)

        print(f"  - 正在提取 {retrieval_solver} 的测试集 (TEST) 特征...")
        test_feats = validation_ndq(model, test_dataloader, device)

        feats_val_list.append(np.array(val_feats))
        feats_test_list.append(np.array(test_feats))

        del model
        torch.cuda.empty_cache()

    # ==========================================================
    # 步骤 2: Scikit-Learn 单层逻辑回归集成 (Ensemble)
    # ==========================================================
    print("\n" + "=" * 60)
    print("开始执行 Scikit-Learn 逻辑回归集成...")

    # 极速特征水平拼接
    X_val = np.column_stack(tuple(feats_val_list))
    X_test = np.column_stack(tuple(feats_test_list))
    y_val = shared_labels_val
    y_test = shared_labels_test

    # 强制重置随机种子，保证像素级一致
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    # 逻辑回归训练
    clf = LogisticRegression(random_state=42, solver='liblinear', max_iter=1000)
    clf.fit(X_val, y_val)

    # 预测并计算准确率
    val_acc = clf.score(X_val, y_val)
    test_acc = clf.score(X_test, y_test)

    # ==========================================================
    # 步骤 3: 打印最终结果
    # ==========================================================

    print("                FINAL RESULTS")

    print(f"  VALIDATION ACCURACY : {val_acc:.4f}  ({val_acc * 100:.2f}%)")
    print(f"  FINAL TEST ACCURACY : {test_acc:.4f}  ({test_acc * 100:.2f}%)")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])