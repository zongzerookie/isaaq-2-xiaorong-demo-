from transformers import RobertaTokenizer, AdamW, get_linear_schedule_with_warmup
import torch
import sys
import argparse
import numpy as np
import random
import os
from transformers import RobertaTokenizerFast, AdamW, get_linear_schedule_with_warmup

# 引入 AdaLoGN 组件
from aux_methods import get_data_ndq, process_data_ndq, training_ndq
from models.new_model import RobertaAdaLoGN


def load_model_weights(model, weight_path):
    """
    全量权重加载：负责将预训练好的 RoBERTa + GNN/Fusion 权重完整加载到新架构中
    """
    print(f"Loading weights from {weight_path} ...")
    if not os.path.exists(weight_path):
        print(f"Error: Weight file not found at {weight_path}")
        return False

    try:
        # 1. 加载检查点
        checkpoint = torch.load(weight_path, map_location='cpu')

        # 2. 提取参数字典 (state_dict)
        if hasattr(checkpoint, 'state_dict'):
            print("Detected model object. Extracting state_dict for migration...")
            state_dict = checkpoint.state_dict()
        else:
            state_dict = checkpoint

        # 3. 迁移参数
        missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)

        print(f"Weights loaded successfully.")
        # 【关键修改】：动态判断 GNN 是否被成功加载
        if len(missing_keys) == 0 or len(missing_keys) < 5:
            print(f"  - [完美匹配] 成功加载了完整的图网络权重 (Backbone + GNN/Fusion)！")
        else:
            print(f"  - [部分匹配] Backbone loaded. Initialized randomly: {len(missing_keys)} layers.")
        return True

    except Exception as e:
        print(f"Error loading weights: {e}")
        return False


def main(argv):
    parser = argparse.ArgumentParser(description='TQA Multiple Choice Task with AdaLoGN')
    required = parser.add_argument_group('required arguments')
    required.add_argument('-r', '--retrieval', choices=['IR', 'NSP', 'NN'], help='retrieval solver for the contexts.',
                          required=True)

    parser.add_argument('-t', '--dataset', default='ndq', choices=['ndq', 'dq'],
                        help='dataset to train the model with.')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'], help='device options: cpu or gpu.')

    # 【关键修改】：将默认预训练权重路径指向您刚刚跑出来的文件
    parser.add_argument('-p', '--pretrainings', default="checkpoints/pretrain_RACE_graph_network_epoch_3.pth",
                        help='path to pretrainings.')

    parser.add_argument('-b', '--batchsize', default=2, type=int,
                        help='Physical batch size per step. Keep small (e.g. 2) for GNN.')
    parser.add_argument('-acc', '--accumulation_steps', default=8, type=int,
                        help='Gradient accumulation steps. Total Batch = b * acc.')

    parser.add_argument('-x', '--maxlen', default=128, type=int, help='max sequence length.')
    parser.add_argument('-l', '--lr', default=1e-5, type=float, help='learning rate.')
    parser.add_argument('-e', '--epochs', default=4, type=int, help='number of epochs.')
    parser.add_argument('-s', '--save', default=False, help='save model at the end of the training',
                        action='store_true')
    # --- 新增：用于动态消融实验的参数 ---
    parser.add_argument('--ablation', default='none',
                        choices=['none', 'no_graph', 'no_gnn', 'no_bias', 'no_gat'],
                        help='Ablation study mode')
    parser.add_argument('--save_dir', default='checkpoints', help='Directory to save weights')
    args = parser.parse_args()
    print(args)

    print(f"Initializing RobertaAdaLoGN for {args.dataset} task...")
    try:
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
    except:
        model = RobertaAdaLoGN.from_pretrained("roberta-large", num_labels=1)

    # 动态注入消融模式！这就是把参数传给您刚才在 new_model.py 里写的逻辑
    model.ablation_mode = args.ablation
    print(f"[*] 当前网络消融模式设定为: {model.ablation_mode}")

    # 加载权重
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

    raw_data_train = get_data_ndq(args.dataset, "train", args.retrieval, tokenizer, args.maxlen)
    raw_data_val = get_data_ndq(args.dataset, "val", args.retrieval, tokenizer, args.maxlen)

    train_dataloader = process_data_ndq(raw_data_train, args.batchsize, "train")
    val_dataloader = process_data_ndq(raw_data_val, args.batchsize, "val")

    optimizer = AdamW(model.parameters(), lr=args.lr, eps=1e-8)

    total_steps = (len(train_dataloader) // args.accumulation_steps) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    print(f"Starting Fine-tuning on TQA dataset using {args.retrieval} retrieval...")

    # =========================================================
    # [关键修改]：接管保存逻辑，确保按 Epoch 独立保存至消融专属文件夹
    # =========================================================
    for epoch in range(args.epochs):
        current_epoch = epoch + 1
        print(f"\n[*] Ablation: {args.ablation} | Solver: {args.retrieval} | Epoch: {current_epoch}/{args.epochs}")

        # 跑 1 个 epoch，并且传入 False 强制关闭原本底层的杂乱保存
        training_ndq(
            model, train_dataloader, val_dataloader, optimizer, scheduler,
            1, args.retrieval, device, False, args.dataset,
            accumulation_steps=args.accumulation_steps
        )

        if args.save:
            # 动态生成专用的消融实验权重文件名
            # 注意：这里的命名格式严格对齐了后续我们 Grid Search 集成脚本所读取的名字！
            save_path = os.path.join(args.save_dir, f"tmc_ndq_adalog_roberta_{args.retrieval}_e{current_epoch}.pth")
            os.makedirs(os.path.dirname(save_path), exist_ok=True)

            # 仅保存模型参数 (state_dict)，避免文件过大
            torch.save(model.state_dict(), save_path)
            print(f"[*] 当前 Epoch 权重已独立保存至: {save_path}")


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main(sys.argv[1:])