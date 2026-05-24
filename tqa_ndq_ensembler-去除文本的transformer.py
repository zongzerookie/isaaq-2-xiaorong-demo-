from transformers import RobertaTokenizerFast
import numpy as np
import json
from tqdm import tqdm
import torch
import random
import sys
import argparse
import os  # === 修改点: 必须导入 os ===

# 引入必要的数据处理函数
from aux_methods import get_data_ndq, process_data_ndq, validation_ndq, get_upper_bound, ensembler
# 引入模型类以进行实例化
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Ensemble logic for TQA NDQ')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')

    parser.add_argument('-p', '--pretrainingslist',
                        default=[
                            "checkpoints/Ablation_no_graph_transformer/tmc_ndq_adalog_roberta_IR_e2.pth",
                            "checkpoints/Ablation_no_graph_transformer/tmc_ndq_adalog_roberta_NSP_e1.pth",
                            "checkpoints/Ablation_no_graph_transformer/tmc_ndq_adalog_roberta_NN_e2.pth"
                        ],
                        help='list of paths of the pretrainings model.')

    parser.add_argument('-x', '--maxlen', default=128, type=int,
                        help='max sequence length. Default: 128 (match training)')
    parser.add_argument('-b', '--batchsize', default=32, type=int, help='size of the batches. Default: 32')
    args = parser.parse_args()
    print(args)

    retrieval_solvers = ["IR", "NSP", "NN"]
    tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")

    max_len = args.maxlen
    batch_size = args.batchsize
    dataset_name = "ndq"

    feats_train = []
    feats_test = []

    if args.device == "gpu":
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    for model_path, retrieval_solver in zip(args.pretrainingslist, retrieval_solvers):
        print(f"\nLoading model for solver: {retrieval_solver} from {model_path}...")

        # =========================================================================
        # === 核心修复点: 自动检测路径，注入消融环境变量，使模型结构与权重匹配 ===
        # =========================================================================
        if "no_graph_transformer" in model_path:
            os.environ["PARAM_L"] = "0"
            print("  -> [结构通知] 已检测到 L=0 消融，正在实例化无 Graph Transformer 结构...")
        else:
            if "PARAM_L" in os.environ: del os.environ["PARAM_L"]

        if "no_text_graph" in model_path:
            os.environ["ABLATION_TYPE"] = "no_text_graph"
            print("  -> [结构通知] 已检测到 Text Graph 消融，正在切断文本图分支...")
        else:
            if "ABLATION_TYPE" in os.environ: del os.environ["ABLATION_TYPE"]
        # =========================================================================

        # 1. 实例化模型结构 (现在它会读取上面的环境变量，变成正确的残缺形态)
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

        # 2. 加载参数字典
        try:
            state_dict = torch.load(model_path, map_location=device)
            # 兼容性处理，防止出现 _keys 丢失等不严格问题
            model.load_state_dict(state_dict, strict=False)
            print("  -> Weights loaded successfully.")
        except Exception as e:
            print(f"Error loading weights for {retrieval_solver}: {e}")
            sys.exit(1)

        model.to(device)
        model.eval()

        print(f"Extracting features for {retrieval_solver} - VAL set")
        raw_data_train = get_data_ndq(dataset_name, "val", retrieval_solver, tokenizer, max_len)
        train_dataloader = process_data_ndq(raw_data_train, batch_size, "val")
        feats_train.append(validation_ndq(model, train_dataloader, device))
        labels_train = raw_data_train[2]

        print(f"Extracting features for {retrieval_solver} - TEST set")
        raw_data_test = get_data_ndq(dataset_name, "test", retrieval_solver, tokenizer, max_len)
        test_dataloader = process_data_ndq(raw_data_test, batch_size, "test")
        feats_test.append(validation_ndq(model, test_dataloader, device))
        labels_test = raw_data_test[2]

        del model
        torch.cuda.empty_cache()

    # 循环结束后，清理环境变量防止污染后续代码
    if "PARAM_L" in os.environ: del os.environ["PARAM_L"]
    if "ABLATION_TYPE" in os.environ: del os.environ["ABLATION_TYPE"]

    print("\nCalculating Upper Bound...")
    upper_bound_train = get_upper_bound(feats_train, labels_train)
    print(f"Upper Bound on Validation Set: {upper_bound_train:.4f}")

    print("\nRunning Ensemble on TEST SET...")
    res_test = ensembler(feats_train, feats_test, labels_train, labels_test)
    print(f"FINAL TEST ENSEMBLE ACCURACY: {res_test:.4f}")

    print("\nRunning Ensemble on VALIDATION SET (Sanity Check)...")
    res_val = ensembler(feats_train, feats_train, labels_train, labels_train)
    print(f"VALIDATION ENSEMBLE ACCURACY: {res_val:.4f}")


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])