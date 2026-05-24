from transformers import RobertaTokenizer
import numpy as np
import torch
import random
import sys
import argparse
import os
import gc

# 导入辅助函数
from aux_methods import get_data_ndq, process_data_ndq, get_data_dq, validation_ndq, validation_dq
from aux_methods import superensembler
from aux_methods import SpatiallyAwareISAAQ
from models.new_model import RobertaAdaLoGN


def main(argv):
    parser = argparse.ArgumentParser(description='Ensembler for Text Graph Ablations')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'])
    parser.add_argument('-x', '--maxlen', default=180, type=int)
    parser.add_argument('-b', '--batchsize', default=32, type=int)
    parser.add_argument('--val_feats', default='features_cache_nodes/adalogn_nodes_val.pt')
    parser.add_argument('--test_feats', default='features_cache_nodes/adalogn_nodes_test.pt')
    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "gpu" and torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained('./checkpoints/roberta-large')
    solvers = ["IR", "NSP", "NN"]

    final_results = {}

    print("\n" + "=" * 80)
    print("🚀 [PIPELINE] 启动文本逻辑大脑 (Text Graph) 专题消融集成测试")
    print("=" * 80)

    # =========================================================================
    # 测试 1: w/o Graph Transformer (L=0) -> 仅测试纯文本 NDQ
    # =========================================================================
    print("\n\n" + "*" * 60)
    print("🎯 [测试 1] w/o Graph Transformer (L=0) -> 纯文本能力 (T-MC & T/F)")
    print("*" * 60)
    os.environ["PARAM_L"] = "0"

    feats_train_ndq, feats_test_ndq = [], []
    labels_train_ndq, labels_test_ndq = None, None

    for i, solver in enumerate(solvers):
        # 读取 epoch 1 的权重
        path = f"checkpoints/Ablation_no_graph_transformer/tmc_ndq_adalog_roberta_{solver}_e1.pth"
        print(f"  加载纯文本模型 [{solver}]: {os.path.basename(path)}")

        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
        model.load_state_dict(torch.load(path, map_location='cpu'), strict=False)
        model.to(device)
        model.eval()

        raw_val = get_data_ndq("ndq", "val", solver, tokenizer, args.maxlen)
        val_loader = process_data_ndq(raw_val, args.batchsize, "val")
        with torch.no_grad():
            feats_train_ndq.append(validation_ndq(model, val_loader, device))
        if labels_train_ndq is None: labels_train_ndq = raw_val[2]

        raw_test = get_data_ndq("ndq", "test", solver, tokenizer, args.maxlen)
        test_loader = process_data_ndq(raw_test, args.batchsize, "test")
        with torch.no_grad():
            feats_test_ndq.append(validation_ndq(model, test_loader, device))
        if labels_test_ndq is None: labels_test_ndq = raw_test[2]

        del model;
        torch.cuda.empty_cache();
        gc.collect()

    res_test_ndq_L0 = superensembler(feats_train_ndq, feats_test_ndq, labels_train_ndq, labels_test_ndq)
    print(f"  ✅ [w/o Graph Transformer] 纯文本 (NDQ) 准确率: {res_test_ndq_L0:.4f}")
    final_results["w/o Graph Transformer (NDQ)"] = res_test_ndq_L0
    if "PARAM_L" in os.environ: del os.environ["PARAM_L"]

    # =========================================================================
    # 测试 2: w/o Text Graph Branch -> 纯文本 NDQ + 图文 DMC
    # =========================================================================
    print("\n\n" + "*" * 60)
    print("🎯 [测试 2] w/o Text Graph Branch -> 全面能力滑坡测试")
    print("*" * 60)
    os.environ["ABLATION_TYPE"] = "no_text_graph"

    # --- 2.1 测纯文本 NDQ ---
    print("\n  >> 2.1 测试纯文本能力 (T-MC & T/F)...")
    feats_train_ndq, feats_test_ndq = [], []
    labels_train_ndq, labels_test_ndq = None, None

    for solver in solvers:
        path = f"checkpoints/Ablation_no_text_graph/tmc_ndq_adalog_roberta_{solver}_e1.pth"
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)
        model.load_state_dict(torch.load(path, map_location='cpu'), strict=False)
        model.to(device);
        model.eval()

        raw_val = get_data_ndq("ndq", "val", solver, tokenizer, args.maxlen)
        val_loader = process_data_ndq(raw_val, args.batchsize, "val")
        with torch.no_grad():
            feats_train_ndq.append(validation_ndq(model, val_loader, device))
        if labels_train_ndq is None: labels_train_ndq = raw_val[2]

        raw_test = get_data_ndq("ndq", "test", solver, tokenizer, args.maxlen)
        test_loader = process_data_ndq(raw_test, args.batchsize, "test")
        with torch.no_grad():
            feats_test_ndq.append(validation_ndq(model, test_loader, device))
        if labels_test_ndq is None: labels_test_ndq = raw_test[2]

        del model;
        torch.cuda.empty_cache();
        gc.collect()

    res_test_ndq_notext = superensembler(feats_train_ndq, feats_test_ndq, labels_train_ndq, labels_test_ndq)
    print(f"  ✅ [w/o Text Graph] 纯文本 (NDQ) 准确率: {res_test_ndq_notext:.4f}")
    final_results["w/o Text Graph Branch (NDQ)"] = res_test_ndq_notext

    # --- 2.2 测图文 DMC ---
    print("\n  >> 2.2 测试图文协同能力 (D-MC)...")
    # DMC 需要 3个 UNFROZEN (基线根目录) + 3个 冻结版 (当前消融目录)
    dmc_paths = [
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_UNFROZEN_IR_e1.pth",
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_UNFROZEN_NSP_e1.pth",
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_UNFROZEN_NN_e1.pth",
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_IR_e1.pth",
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_NSP_e1.pth",
        "checkpoints/Ablation_no_text_graph/dmc_dq_roberta_SPATIAL_NN_e1.pth"
    ]
    dmc_solvers = ["IR", "NSP", "NN", "IR", "NSP", "NN"]

    feats_train_dmc, feats_test_dmc = [], []
    labels_train_dmc, labels_test_dmc = None, None

    for path, solver in zip(dmc_paths, dmc_solvers):
        model = SpatiallyAwareISAAQ()
        model.load_state_dict(torch.load(path, map_location='cpu'))
        model.to(device);
        model.eval()

        raw_val = get_data_dq("val", solver, tokenizer, args.maxlen, feature_file=args.val_feats)
        with torch.no_grad():
            feats_train_dmc.append(validation_dq(model, raw_val, args.batchsize, device))
        if labels_train_dmc is None: labels_train_dmc = raw_val[-1]

        raw_test = get_data_dq("test", solver, tokenizer, args.maxlen, feature_file=args.test_feats)
        with torch.no_grad():
            feats_test_dmc.append(validation_dq(model, raw_test, args.batchsize, device))
        if labels_test_dmc is None: labels_test_dmc = raw_test[-1]

        del model;
        torch.cuda.empty_cache();
        gc.collect()

    res_test_dmc_notext = superensembler(feats_train_dmc, feats_test_dmc, labels_train_dmc, labels_test_dmc)
    print(f"  ✅ [w/o Text Graph] 图文题 (D-MC) 准确率: {res_test_dmc_notext:.4f}")
    final_results["w/o Text Graph Branch (D-MC)"] = res_test_dmc_notext

    if "ABLATION_TYPE" in os.environ: del os.environ["ABLATION_TYPE"]

    # ==========================================
    # 打印终极结果用于填入论文
    # ==========================================
    print("\n\n" + "=" * 60)
    print("📝 论文填空数据 (准确率)")
    print("=" * 60)
    for k, v in final_results.items():
        print(f" - {k:<35}: {v * 100:.2f}%")
    print("\n💡 如何填入论文 X.X%？")
    print("请用你完整的 Baseline 准确率 减去 上面对应任务的准确率，就是下降的百分点！")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])