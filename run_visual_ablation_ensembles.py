#视觉消融的全自动，权重文件在G盘
from transformers import RobertaTokenizer

import numpy as np
import os
import torch
import random
import sys
import argparse
import gc

# 导入您项目中的核心模块
from aux_methods import get_data_dq, validation_dq, superensembler
from aux_methods import SpatiallyAwareISAAQ


def main():
    parser = argparse.ArgumentParser(description='Visual Ablation Ensemble Tool (6 Weights)')
    parser.add_argument('-d', '--device', default='gpu', choices=['gpu', 'cpu'])
    parser.add_argument('-x', '--maxlen', default=180, type=int)
    parser.add_argument('-b', '--batchsize', default=32, type=int)
    parser.add_argument('--val_feats', default='features_cache_nodes/adalogn_nodes_val.pt')
    parser.add_argument('--test_feats', default='features_cache_nodes/adalogn_nodes_test.pt')
    args = parser.parse_args()

    print("=" * 60)
    print("🚀 开始视觉消融自动化集成 (6 权重 Super Ensemble) 🚀")
    print("=" * 60)

    device = torch.device("cuda" if args.device == "gpu" and torch.cuda.is_available() else "cpu")
    tokenizer = RobertaTokenizer.from_pretrained('./checkpoints/roberta-large')

    # 【核心修改】：定义 6 个权重的配置 (状态 + 检索方式)
    model_configs = [
        ("UNFROZEN", "IR"),
        ("UNFROZEN", "NSP"),
        ("UNFROZEN", "NN"),
        ("FROZEN", "IR"),
        ("FROZEN", "NSP"),
        ("FROZEN", "NN")
    ]

    ablation_dirs = [
        r"G:\视觉消融1",
        r"G:\视觉消融2",
        r"G:\视觉消融3"
    ]

    for base_path in ablation_dirs:
        exp_name = os.path.basename(base_path)
        res_dir = os.path.join("train_result", exp_name)
        os.makedirs(res_dir, exist_ok=True)
        out_file = os.path.join(res_dir, "ensemble_e1_results_6weights.txt")

        print(f"\n" + "★" * 60)
        print(f"★ 正在处理: {exp_name}")
        print(f"★ 权重根目录: {base_path}")
        print("★" * 60)

        feats_train = []
        feats_test = []
        labels_train = []
        labels_test = []
        missing_flag = False

        # 依次处理 6 个权重
        for i, (state, solver) in enumerate(model_configs):
            # 自动拼接文件名
            if state == "UNFROZEN":
                file_name = f"dmc_dq_roberta_SPATIAL_UNFROZEN_{solver}_e1.pth"
            else:
                file_name = f"dmc_dq_roberta_SPATIAL_{solver}_e1.pth"

            model_path = os.path.join(base_path, file_name)

            if not os.path.exists(model_path):
                print(f"  [跳过] 找不到权重文件: {model_path}")
                missing_flag = True
                break

            print(f"  -> [{i + 1}/6] 正在提取 {state} - {solver} (Epoch 1)...")

            # 实例化并加载模型
            model = SpatiallyAwareISAAQ()
            try:
                state_dict = torch.load(model_path, map_location='cpu')
                model.load_state_dict(state_dict)
                model.to(device)
                model.eval()
            except Exception as e:
                print(f"    [错误] 模型加载失败: {e}")
                missing_flag = True
                break

            # 执行推理 - 验证集
            raw_val = get_data_dq("val", solver, tokenizer, args.maxlen, feature_file=args.val_feats)
            with torch.no_grad():
                val_logits = validation_dq(model, raw_val, args.batchsize, device)
            feats_train.append(val_logits)
            if len(labels_train) == 0: labels_train = raw_val[-1]

            # 执行推理 - 测试集
            raw_test = get_data_dq("test", solver, tokenizer, args.maxlen, feature_file=args.test_feats)
            with torch.no_grad():
                test_logits = validation_dq(model, raw_test, args.batchsize, device)
            feats_test.append(test_logits)
            if len(labels_test) == 0: labels_test = raw_test[-1]

            # 清理显存 (由于跑 6 个模型，这一步极其重要)
            del model
            torch.cuda.empty_cache()
            gc.collect()

        if missing_flag:
            print(f"  [警告] {exp_name} 的 6 个权重不全，跳过该变体的集成。请检查 G 盘文件是否完整。")
            continue

        print(f"\n[系统] 成功提取 6 组特征，正在进行超级集成 (Super Ensemble)...")

        test_acc = superensembler(feats_train, feats_test, labels_train, labels_test)
        val_acc = superensembler(feats_train, feats_train, labels_train, labels_train)

        report = (
            f"=== {exp_name} 视觉消融集成报告 (6 权重版) ===\n"
            f"权重来源: {base_path}\n"
            f"集成策略: 3 UNFROZEN (e1) + 3 FROZEN (e1)\n"
            f"----------------------------------\n"
            f"VALIDATION ACCURACY: {val_acc:.4f}\n"
            f"FINAL TEST ACCURACY:  {test_acc:.4f}\n"
            f"==================================\n"
        )

        print(report)
        with open(out_file, "w", encoding="utf-8") as f:
            f.write(report)
        print(f"✅ 结果已保存至: {out_file}")

    print("\n" + "=" * 60)
    print("🎉 所有视觉消融（6权重版）集成已圆满完成！")
    print("=" * 60)


if __name__ == "__main__":
    seed_val = 42
    random.seed(seed_val)
    np.random.seed(seed_val)
    torch.manual_seed(seed_val)
    torch.cuda.manual_seed_all(seed_val)
    main()