import os
import subprocess
import sys
import shutil
import glob


def run_cmd(cmd_list, env=None):
    try:
        subprocess.run(cmd_list, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print(f"❌ [错误] 运行失败，退出码: {e.returncode}")
        sys.exit(e.returncode)


def main():
    print("🚀 [PIPELINE] 启动文本通路专题消融实验 (完善全流程版)...")
    my_env = os.environ.copy()

    # 极速模式：设置为 2 个 Epoch
    my_env["FAST_EPOCHS"] = "1"

    # =========================================================
    # 实验 1: w/o Graph Transformer (L=0)
    # 注：图层数变化主要影响逻辑聚合，通常跑第二阶段或纯文本即可
    # =========================================================
    print("\n" + "=" * 60 + "\n🔬 正在运行: w/o Graph Transformer (L=0)\n" + "=" * 60)
    my_env["PARAM_L"] = "0"

    for solver in ["IR", "NSP", "NN"]:
        run_cmd([sys.executable, "tqa_ndq_mc.py", "-r", solver, "-s", "-e", "2"], env=my_env)

    os.makedirs("checkpoints/Ablation_no_graph_transformer", exist_ok=True)
    for f in glob.glob("checkpoints/tmc_ndq_*.pth"):
        shutil.move(f, os.path.join("checkpoints/Ablation_no_graph_transformer", os.path.basename(f)))

    del my_env["PARAM_L"]

    # =========================================================
    # 实验 2: w/o Text Graph Branch (完善版：双阶段完整训练)
    # =========================================================
    print("\n" + "=" * 60 + "\n🔬 正在运行: w/o Text Graph Branch (Phase 1 + 2)\n" + "=" * 60)
    my_env["ABLATION_TYPE"] = "no_text_graph"

    # 2.1 跑纯文本 NDQ
    for solver in ["IR", "NSP", "NN"]:
        run_cmd([sys.executable, "tqa_ndq_mc.py", "-r", solver, "-s", "-e", "2"], env=my_env)

    # 2.2 跑图文 DMC 阶段 1 (解冻主干训练) -> 生成专属的 UNFROZEN 权重
    print("▶️ [阶段 1] 正在重新训练 no_text_graph 模式下的 RoBERTa 主干...")
    script1 = os.path.join("train_run", "dmc_run_training.py")
    run_cmd([sys.executable, script1], env=my_env)

    # 2.3 跑图文 DMC 阶段 2 (冻结微调)
    print("▶️ [阶段 2] 正在进行最终融合微调...")
    script2 = os.path.join("train_run", "dmc_run_training-2.py")
    run_cmd([sys.executable, script2], env=my_env)

    # 归档归纳
    os.makedirs("checkpoints/Ablation_no_text_graph", exist_ok=True)

    # 【修改关键】：同时匹配常规权重和 UNFROZEN 权重
    for f in glob.glob("checkpoints/*.pth"):
        if "tmc_ndq_" in f or "dmc_dq_" in f:
            # 只有当它是刚才生成的（不在其他消融文件夹里）才移动
            if os.path.isfile(f):
                shutil.move(f, os.path.join("checkpoints/Ablation_no_text_graph", os.path.basename(f)))

    print(f"\n🎉 完善版文本消融实验跑完！Ablation_no_text_graph 现在包含专属的 UNFROZEN 权重。")


if __name__ == "__main__":
    main()