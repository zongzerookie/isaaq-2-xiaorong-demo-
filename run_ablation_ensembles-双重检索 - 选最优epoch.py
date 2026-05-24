from transformers import RobertaTokenizer
import numpy as np
import torch
import random
import sys
import argparse
import os
import gc

# 导入辅助函数和新模型类
from aux_methods import get_data_ndq, process_data_ndq, get_data_dq, validation_ndq, validation_dq
from aux_methods import get_upper_bound, superensembler, ensembler
from aux_methods import SpatiallyAwareISAAQ


def main(argv):
    parser = argparse.ArgumentParser(description='Automated Ensembler for All Ablation Studies (Optimal Epochs)')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'],
                        help='device to train the model with. Options: cpu or gpu. Default: gpu')
    parser.add_argument('-x', '--maxlen', default=180, type=int, help='max sequence length. Default: 180')
    parser.add_argument('-b', '--batchsize', default=32, type=int, help='size of the batches. Default: 32')
    parser.add_argument('--val_feats', default='features_cache_nodes/adalogn_nodes_val.pt',
                        help='Path to AdaLoGN features for Validation set')
    parser.add_argument('--test_feats', default='features_cache_nodes/adalogn_nodes_test.pt',
                        help='Path to AdaLoGN features for Test set')

    args = parser.parse_args()

    device = torch.device("cuda" if args.device == "gpu" and torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained('./checkpoints/roberta-large')
    max_len = args.maxlen
    batch_size = args.batchsize

    # ====================================================================
    # 【核心升级】：最优 Epoch 动态映射字典 (基于日志解析)
    # ====================================================================
    best_weights_map = {
        "Ablation_no_q_guide": [
            "dmc_dq_roberta_SPATIAL_UNFROZEN_IR_e4.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NSP_e4.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NN_e4.pth",
            "dmc_dq_roberta_SPATIAL_IR_e3.pth",
            "dmc_dq_roberta_SPATIAL_NSP_e1.pth",
            "dmc_dq_roberta_SPATIAL_NN_e1.pth"
        ],
        "Ablation_no_v_guide": [
            "dmc_dq_roberta_SPATIAL_UNFROZEN_IR_e4.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NSP_e4.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NN_e4.pth",
            "dmc_dq_roberta_SPATIAL_IR_e2.pth",
            "dmc_dq_roberta_SPATIAL_NSP_e4.pth",
            "dmc_dq_roberta_SPATIAL_NN_e3.pth"
        ],
        "Ablation_late_fusion": [
            "dmc_dq_roberta_SPATIAL_UNFROZEN_IR_e2.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NSP_e3.pth",
            "dmc_dq_roberta_SPATIAL_UNFROZEN_NN_e3.pth",
            "dmc_dq_roberta_SPATIAL_IR_e2.pth",
            "dmc_dq_roberta_SPATIAL_NSP_e4.pth",
            "dmc_dq_roberta_SPATIAL_NN_e3.pth"
        ]
    }

    model_types = ["dmc"] * 6
    retrieval_solvers = ["IR", "NSP", "NN", "IR", "NSP", "NN"]

    final_results_summary = {}

    print("\n" + "=" * 80)
    print("🚀 [PIPELINE] 启动消融实验一键全自动集成 (最优 Epoch 寻优模式)")
    print("=" * 80)

    for ablation, weight_filenames in best_weights_map.items():
        print(f"\n\n{'*' * 60}")
        print(f"🎯 正在评估消融实验: {ablation}")
        print(f"{'*' * 60}")

        # 注入环境变量，告知模型当前的网络结构
        current_ablation_type = ablation.replace("Ablation_", "")
        os.environ["ABLATION_TYPE"] = current_ablation_type
        print(f"  [系统] 已开启消融结构模式: {current_ablation_type}")

        base_dir = os.path.join("checkpoints", ablation)
        current_paths = [os.path.join(base_dir, fname) for fname in weight_filenames]

        missing_files = [p for p in current_paths if not os.path.exists(p)]
        if missing_files:
            print(f"⚠️ [警告] {ablation} 缺少以下最优权重文件，将跳过此消融:")
            for mf in missing_files:
                print(f"  - {mf}")

            if "ABLATION_TYPE" in os.environ:
                del os.environ["ABLATION_TYPE"]
            continue

        feats_train = []
        feats_test = []
        labels_train = None
        labels_test = None

        for i, (path, m_type, solver) in enumerate(zip(current_paths, model_types, retrieval_solvers)):
            print(f"\n  [Model {i + 1}/6] Solver={solver} | File={os.path.basename(path)}")

            model = SpatiallyAwareISAAQ()
            try:
                state_dict = torch.load(path, map_location='cpu')
                model.load_state_dict(state_dict)
            except Exception as e:
                print(f"  ❌ 权重加载失败: {e}")
                sys.exit(1)

            model.to(device)
            model.eval()

            raw_data_val = get_data_dq("val", solver, tokenizer, max_len, feature_file=args.val_feats)
            with torch.no_grad():
                val_logits = validation_dq(model, raw_data_val, batch_size, device)
            feats_train.append(val_logits)

            if labels_train is None:
                labels_train = raw_data_val[-1]

            raw_data_test = get_data_dq("test", solver, tokenizer, max_len, feature_file=args.test_feats)
            with torch.no_grad():
                test_logits = validation_dq(model, raw_data_test, batch_size, device)
            feats_test.append(test_logits)

            if labels_test is None:
                labels_test = raw_data_test[-1]

            del model
            torch.cuda.empty_cache()
            gc.collect()

        print(f"\n  => 正在计算 {ablation} 的逻辑回归集成得分...")
        res_test = superensembler(feats_train, feats_test, labels_train, labels_test)
        res_val = superensembler(feats_train, feats_train, labels_train, labels_train)

        print(f"  ✅ {ablation} 测试集得分: {res_test:.4f} (验证集: {res_val:.4f})")

        final_results_summary[ablation] = {
            "test": res_test,
            "val": res_val
        }

        # 清理环境变量
        if "ABLATION_TYPE" in os.environ:
            del os.environ["ABLATION_TYPE"]

    # 打印最终的 Markdown 格式对比汇总表
    print("\n\n" + "=" * 60)
    print("🏆 消融实验集成结果终极汇总表 🏆")
    print("=" * 60)
    print(f"{'Ablation Variant':<25} | {'Val Acc':<10} | {'Test Acc (D-MC)':<15}")
    print("-" * 60)
    for ab, scores in final_results_summary.items():
        print(f"{ab:<25} | {scores['val']:<10.4f} | {scores['test']:<15.4f}")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)

    main(sys.argv[1:])