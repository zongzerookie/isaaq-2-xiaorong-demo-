import argparse
import os
import random
import sys

import numpy as np
import torch
from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup

from aux_methods import get_data_race, process_data_ndq, training_ndq
from models.new_model import RobertaAdaLoGN


def load_model_weights(model, weight_path):
    print(f"Loading weights from {weight_path} ...")
    if not os.path.exists(weight_path):
        print(f"Error: Weight file not found at {weight_path}")
        return False

    try:
        checkpoint = torch.load(weight_path, map_location='cpu')
        if hasattr(checkpoint, 'state_dict'):
            state_dict = checkpoint.state_dict()
        else:
            state_dict = checkpoint

        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        print(f"Weights loaded successfully.")
        print(f"  - Backbone loaded (RoBERTa weights).")
        print(f"  - Initialized randomly: {len(missing_keys)} layers (GNN/Fusion layers).")
        return True
    except Exception as e:
        print(f"Error loading weights: {e}")
        return False


def main(argv):
    parser = argparse.ArgumentParser(description='RACE Pretraining with AdaLoGN')
    required = parser.add_argument_group('required arguments')
    required.add_argument('-r', '--retrieval', choices=['IR', 'NSP', 'NN'], help='retrieval solver for the contexts.',
                          required=True)

    parser.add_argument('-t', '--dataset', default='RACE', help='dataset to train the model with.')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'], help='device options: cpu or gpu.')
    parser.add_argument('-p', '--pretrainings', default="checkpoints/pretrainings_e4.pth", help='path to pretrainings.')

    parser.add_argument('-b', '--batchsize', default=2, type=int,
                        help='Physical batch size per step. Keep small (e.g. 2) for GNN.')
    parser.add_argument('-acc', '--accumulation_steps', default=8, type=int,
                        help='Gradient accumulation steps. Total Batch = b * acc.')

    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length.')
    parser.add_argument('-l', '--lr', default=1e-5, type=float, help='learning rate.')

    # 【修改点 1】: 将默认 epoch 改为 3
    parser.add_argument('-e', '--epochs', default=3, type=int, help='number of epochs.')

    parser.add_argument('-s', '--save', default=False, help='save model at the end of the training',
                        action='store_true')
    args = parser.parse_args()
    print(args)

    print(f"Initializing RobertaAdaLoGN for RACE Pretraining task...")
    try:
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
    except:
        model = RobertaAdaLoGN.from_pretrained("roberta-large", num_labels=1)

    if args.pretrainings:
        success = load_model_weights(model, args.pretrainings)
        if not success:
            print("WARNING: Using random initialization for backbone!")

    try:
        print("Initializing RobertaTokenizerFast...")
        tokenizer = RobertaTokenizerFast.from_pretrained("./checkpoints/roberta-large")
    except:
        print("Warning: Local path failed, trying download...")
        tokenizer = RobertaTokenizerFast.from_pretrained('roberta-large')

    if args.device == "gpu":
        device = torch.device("cuda")
        model.cuda()
    else:
        device = torch.device("cpu")
        model.cpu()

    model.zero_grad()

    race_data_dir = "data/RACE"
    print(f"Loading RACE data from {race_data_dir}...")
    raw_data_train = get_data_race(race_data_dir, "train", tokenizer, args.maxlen)
    raw_data_val = get_data_race(race_data_dir, "dev", tokenizer, args.maxlen)

    train_dataloader = process_data_ndq(raw_data_train, args.batchsize, "train")
    val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

    optimizer = AdamW(model.parameters(), lr=args.lr, eps=1e-8)
    total_steps = (len(train_dataloader) // args.accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    print("Starting Global Pretraining on RACE dataset...")

    # =========================================================================
    # 【修改点 2】: 外层控制 epoch 循环，实现每个 epoch 独立保存
    # =========================================================================
    for epoch in range(args.epochs):
        current_epoch = epoch + 1
        print("\n" + "=" * 50)
        print(f"[*] 开始执行 RACE 预训练 - Epoch: {current_epoch} / {args.epochs}")
        print("=" * 50)

        # 每次传递 epochs=1 给底层函数，但 optimizer 和 scheduler 会在循环中持续更新
        training_ndq(
            model, train_dataloader, val_dataloader, optimizer, scheduler,
            1, args.retrieval, device, False, args.dataset,
            accumulation_steps=args.accumulation_steps
        )

        # 当前 Epoch 结束后立即保存
        if args.save:
            # 动态生成带有 epoch 编号的文件名
            save_path = f"checkpoints/pretrain_RACE_graph_network_epoch_{current_epoch}.pth"
            os.makedirs(os.path.dirname(save_path), exist_ok=True)
            torch.save(model, save_path)
            print(f"[*] 已成功保存第 {current_epoch} 个 epoch 的图网络权重至: {save_path}")

    print("\n" + "=" * 60)
    print("[*] 恭喜！所有 Epoch 的 RACE 全局预训练均已完成！")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main(sys.argv[1:])