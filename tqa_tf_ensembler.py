from transformers import RobertaTokenizerFast
import numpy as np
import json
from tqdm import tqdm
import torch
import random
import sys
import argparse
import os

from aux_methods import get_data_tf, process_data_ndq, validation_tf, get_upper_bound, ensembler
# 引入您的图网络模型架构
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-p', '--pretrainingslist',
                        default=["checkpoints/tf_roberta_IR_e2.pth", "checkpoints/tf_roberta_NSP_e2.pth",
                                 "checkpoints/tf_roberta_NN_e1.pth"],
                        help='list of paths of the pretrainings model. They must be three.')

    parser.add_argument('-x', '--maxlen', default=64, type=int, help='max sequence length. Default: 64')
    parser.add_argument('-b', '--batchsize', default=512, type=int, help='size of the batches. Default: 512')
    args = parser.parse_args()
    print(args)

    retrieval_solvers = ["IR", "NSP", "NN"]

    try:
        tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    except:
        tokenizer = RobertaTokenizerFast.from_pretrained("roberta-large")

    max_len = args.maxlen
    batch_size = args.batchsize

    feats_train = []
    feats_test = []

    for weight_path, retrieval_solver in zip(args.pretrainingslist, retrieval_solvers):
        print("\n" + "=" * 50)
        print(f"[{retrieval_solver}] 正在加载模型权重: {weight_path}")
        print("=" * 50)

        # 1. 实例化模型 (判断题 TF 默认二分类)
        try:
            model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large")
        except:
            model = RobertaAdaLoGN.from_pretrained("roberta-large")

        # 2. 读取 state_dict 并加载到模型中
        try:
            state_dict = torch.load(weight_path, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"Error loading weights from {weight_path}: {e}")
            continue

        # 3. 将完整的模型推向 GPU
        if args.device == "gpu":
            device = torch.device("cuda")
            model.cuda()
        if args.device == "cpu":
            device = torch.device("cpu")
            model.cpu()

        model.eval()

        print(f"\n{retrieval_solver}")
        print("val")
        raw_data_train = get_data_tf("val", retrieval_solver, tokenizer, max_len)
        train_dataloader = process_data_ndq(raw_data_train, batch_size, "val")
        feats_train.append(validation_tf(model, train_dataloader, device))

        # 【核心修复】：真正的 labels_list 在索引 2 的位置
        labels_train = raw_data_train[2]

        print("test")
        raw_data_test = get_data_tf("test", retrieval_solver, tokenizer, max_len)
        test_dataloader = process_data_ndq(raw_data_test, batch_size, "test")
        feats_test.append(validation_tf(model, test_dataloader, device))

        # 【核心修复】：真正的 labels_list 在索引 2 的位置
        labels_test = raw_data_test[2]

        # 防爆显存：当前模型特征提取完毕后，直接从显存中销毁
        del model
        torch.cuda.empty_cache()

    upper_bound_train = get_upper_bound(feats_train, labels_train)
    res = ensembler(feats_train, feats_test, labels_train, labels_test)
    print("\nFINAL RESULTS:")
    print("TEST SET: ")
    print(res)

    res = ensembler(feats_test, feats_train, labels_test, labels_train)
    print("VALIDATION SET: ")
    print(res)


if __name__ == "__main__":
    # Set the seed value all over the place to make this reproducible.
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])