import os
import sys
import glob
import torch
import random
import numpy as np
import argparse
import gc
from transformers import RobertaTokenizer

# 导入辅助函数
from aux_methods import get_data_ndq, process_data_ndq, get_data_dq, validation_ndq, validation_dq
from aux_methods import superensembler
from aux_methods import SpatiallyAwareISAAQ

# 导入纯文本模型
try:
    from models.new_model import RobertaAdaLoGN
except ImportError:
    print("❌ 无法导入 RobertaAdaLoGN，请检查路径。")
    sys.exit(1)


def find_latest_weight_fuzzy(base_dir, keywords):
    """【更新】模糊搜索寻找权重文件：支持任意前缀组合"""
    files = glob.glob(os.path.join(base_dir, "*.pth"))
    valid_files = []
    for f in files:
        basename = os.path.basename(f)
        # 必须同时包含所有关键词 (例如 'ndq' 和 'IR')，且排除 UNFROZEN
        if all(k in basename for k in keywords) and "UNFROZEN" not in basename:
            valid_files.append(f)

    if not valid_files:
        return None
    # 按照文件名排序，默认取最后一个 (例如 e4 往往排在 e1 后面)
    valid_files.sort()
    return valid_files[-1]


def evaluate_ndq(ablation_name, device, tokenizer, max_len, batch_size):
    """评估纯文本题 (NDQ)"""
    print(f"\n  [NDQ 评估] 正在加载纯文本题数据与模型...")
    base_dir = os.path.join("checkpoints", ablation_name)
    solvers = ["IR", "NSP", "NN"]

    feats_train, feats_test = [], []
    labels_train, labels_test = None, None

    for solver in solvers:
        # 【更新】使用模糊搜索，只要文件名包含 "ndq" 和 对应的 solver 即可
        weight_path = find_latest_weight_fuzzy(base_dir, ["ndq", solver])

        if not weight_path:
            print(f"  ⚠️ 跳过 {solver}: 找不到包含 'ndq' 和 '{solver}' 的权重文件。")
            continue

        print(f"    -> 成功加载权重: {os.path.basename(weight_path)}")
        model = RobertaAdaLoGN.from_pretrained("./checkpoints/roberta-large", num_labels=1)

        try:
            state_dict = torch.load(weight_path, map_location='cpu')
            model.load_state_dict(state_dict, strict=False)
        except Exception as e:
            print(f"    ❌ 权重加载失败: {e}")
            continue

        model.to(device)
        model.eval()

        # 推理 Validation Set
        raw_data_val = get_data_ndq("dq", "val", solver, tokenizer, max_len)
        val_loader = process_data_ndq(raw_data_val, batch_size, "val")
        with torch.no_grad():
            val_logits = validation_ndq(model, val_loader, device)
        feats_train.append(val_logits)
        if labels_train is None:
            labels_train = raw_data_val[2]

        # 推理 Test Set
        raw_data_test = get_data_ndq("dq", "test", solver, tokenizer, max_len)
        test_loader = process_data_ndq(raw_data_test, batch_size, "test")
        with torch.no_grad():
            test_logits = validation_ndq(model, test_loader, device)
        feats_test.append(test_logits)
        if labels_test is None:
            labels_test = raw_data_test[2]

        del model
        torch.cuda.empty_cache()
        gc.collect()

    if not feats_test:
        return 0.0

    print(f"  => 正在计算 {ablation_name} (NDQ) 集成得分...")
    res_test = superensembler(feats_train, feats_test, labels_train, labels_test)
    return res_test


def evaluate_dmc(ablation_name, device, tokenizer, max_len, batch_size, val_feats, test_feats):
    """评估图文题 (DMC)"""
    print(f"\n  [DMC 评估] 正在加载图文题数据与模型...")
    base_dir = os.path.join("checkpoints", ablation_name)

    # 因为我们采用了“加速消融”，只有 3 个 Frozen 权重，直接定位它们
    solvers = ["IR", "NSP", "NN"]

    feats_train, feats_test = [], []
    labels_train, labels_test = None, None

    for solver in solvers:
        # 【更新】模糊搜索 DMC 权重
        weight_path = find_latest_weight_fuzzy(base_dir, ["dmc", solver])

        if not weight_path:
            print(f"  ⚠️ 跳过 {solver}: 找不到包含 'dmc' 和 '{solver}' 的权重文件。")
            continue

        print(f"    -> 成功加载权重: {os.path.basename(weight_path)}")

        model = SpatiallyAwareISAAQ()
        try:
            state_dict = torch.load(weight_path, map_location='cpu')
            model.load_state_dict(state_dict)
        except Exception as e:
            print(f"    ❌ 权重加载失败: {e}")
            continue

        model.to(device)
        model.eval()

        raw_data_val = get_data_dq("val", solver, tokenizer, max_len, feature_file=val_feats)
        with torch.no_grad():
            val_logits = validation_dq(model, raw_data_val, batch_size, device)
        feats_train.append(val_logits)
        if labels_train is None: labels_train = raw_data_val[-1]

        raw_data_test = get_data_dq("test", solver, tokenizer, max_len, feature_file=test_feats)
        with torch.no_grad():
            test_logits = validation_dq(model, raw_data_test, batch_size, device)
        feats_test.append(test_logits)
        if labels_test is None: labels_test = raw_data_test[-1]

        del model
        torch.cuda.empty_cache()
        gc.collect()

    if not feats_test:
        return 0.0

    print(f"  => 正在计算 {ablation_name} (DMC) 集成得分...")
    res_test = superensembler(feats_train, feats_test, labels_train, labels_test)
    return res_test


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained('./checkpoints/roberta-large')
    max_len = 180
    batch_size = 32
    val_feats = 'features_cache_nodes/adalogn_nodes_val.pt'
    test_feats = 'features_cache_nodes/adalogn_nodes_test.pt'

    results = {}

    print("=" * 80)
    print("🚀 [PIPELINE] 启动文本通路专题消融测试 (自动模糊匹配版)")
    print("=" * 80)

    # =========================================================
    # 1. 评估 w/o Graph Transformer (仅影响纯文本 NDQ)
    # =========================================================
    ab_name_1 = "Ablation_no_graph_transformer"
    print(f"\n🎯 正在评估: {ab_name_1}")
    os.environ["PARAM_L"] = "0"  # [核心！] 强行将图层数设为0
    print(f"  [系统] 已开启消融结构模式: PARAM_L = 0")

    ndq_acc_1 = evaluate_ndq(ab_name_1, device, tokenizer, max_len, batch_size)
    results["w/o Graph Transformer"] = {"NDQ (Text)": ndq_acc_1, "DMC (Diagram)": "N/A (Not Affected)"}

    del os.environ["PARAM_L"]

    # =========================================================
    # 2. 评估 w/o Text Graph Branch (影响纯文本 NDQ 和图文 DMC)
    # =========================================================
    ab_name_2 = "Ablation_no_text_graph"
    print(f"\n🎯 正在评估: {ab_name_2}")
    os.environ["ABLATION_TYPE"] = "no_text_graph"  # [核心！] 切断文本图分支
    print(f"  [系统] 已开启消融结构模式: ABLATION_TYPE = no_text_graph")

    ndq_acc_2 = evaluate_ndq(ab_name_2, device, tokenizer, max_len, batch_size)
    dmc_acc_2 = evaluate_dmc(ab_name_2, device, tokenizer, max_len, batch_size, val_feats, test_feats)

    results["w/o Text Graph Branch"] = {"NDQ (Text)": ndq_acc_2, "DMC (Diagram)": dmc_acc_2}

    if "ABLATION_TYPE" in os.environ:
        del os.environ["ABLATION_TYPE"]

    # =========================================================
    # 打印最终结果表
    # =========================================================
    print("\n\n" + "=" * 70)
    print("🏆 文本通路消融实验集成结果终极汇总表 🏆")
    print("=" * 70)
    print(f"{'Ablation Variant':<30} | {'NDQ Acc (T-MC & T/F)':<20} | {'DMC Acc (Diagram)':<20}")
    print("-" * 70)
    for k, v in results.items():
        ndq_str = f"{v['NDQ (Text)']:.4f}" if isinstance(v['NDQ (Text)'], float) else str(v['NDQ (Text)'])
        dmc_str = f"{v['DMC (Diagram)']:.4f}" if isinstance(v['DMC (Diagram)'], float) else str(v['DMC (Diagram)'])
        print(f"{k:<30} | {ndq_str:<20} | {dmc_str:<20}")
    print("=" * 70)
    print("💡 提示：请将上方数值与您的 Baseline 模型准确率相减，即可得到论文中所需的 '下降了 X.X%' 数据！\n")


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main()