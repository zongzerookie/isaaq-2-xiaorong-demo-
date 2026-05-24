#zhiqian1shuangchong之前双重检索跑的实验断了，这个接上
import os
import subprocess
import sys
import shutil
import glob


def main():
    base_log_dir = "train_result"
    base_ckpt_dir = "checkpoints"

    print("🚀 [RECOVERY MODE] 电脑重启恢复模式启动，接力未完成的实验...")

    # ==========================================================
    # 恢复部分 1：继续完成 no_v_guide (自动跳过已完成的 IR)
    # ==========================================================
    ab = "no_v_guide"
    print(f"\n{'=' * 80}")
    print(f"🔥 [RECOVERY] 继续运行消融变体: {ab} (接力阶段 2)")
    print(f"{'=' * 80}")

    os.environ["ABLATION_TYPE"] = ab
    # 【核心修改】：通知 script2 自动跳过 IR
    os.environ["SKIP_IR_PHASE2"] = "1"

    script2 = os.path.join("train_run", "dmc_run_training-2.py")

    try:
        print(f"▶️ [PIPELINE] 正在执行: {script2} (跳过了 script1, 且会自动跳过 IR)")
        subprocess.run([sys.executable, script2], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ [PIPELINE] 消融 {ab} 运行失败，退出流水线。")
        sys.exit(e.returncode)

    # 运行完毕后，归档 no_v_guide
    target_log_dir = os.path.join(base_log_dir, f"Ablation_{ab}")
    os.makedirs(target_log_dir, exist_ok=True)
    for log_file in glob.glob(os.path.join(base_log_dir, "dmc_*.txt")):
        if os.path.isfile(log_file):
            shutil.move(log_file, os.path.join(target_log_dir, os.path.basename(log_file)))

    target_ckpt_dir = os.path.join(base_ckpt_dir, f"Ablation_{ab}")
    os.makedirs(target_ckpt_dir, exist_ok=True)
    for ckpt_file in glob.glob(os.path.join(base_ckpt_dir, "dmc_dq_roberta_SPATIAL*.pth")):
        if os.path.isfile(ckpt_file):
            shutil.move(ckpt_file, os.path.join(target_ckpt_dir, os.path.basename(ckpt_file)))
    print(f"✅ [PIPELINE] {ab} 的日志和权重已成功归档！")

    # ==========================================================
    # 恢复部分 2：正常运行最后剩下的 late_fusion (恢复完整流程)
    # ==========================================================
    ab = "late_fusion"
    print(f"\n{'=' * 80}")
    print(f"🔥 [PIPELINE] 正常运行消融变体: {ab}")
    print(f"{'=' * 80}")

    os.environ["ABLATION_TYPE"] = ab
    # 【核心修改】：清除跳过指令，让 late_fusion 完整运行 IR, NSP, NN
    if "SKIP_IR_PHASE2" in os.environ:
        del os.environ["SKIP_IR_PHASE2"]

    script1 = os.path.join("train_run", "dmc_run_training.py")

    try:
        print(f"▶️ [PIPELINE] 正在执行阶段 1: {script1}")
        subprocess.run([sys.executable, script1], check=True)

        print(f"▶️ [PIPELINE] 正在执行阶段 2: {script2}")
        subprocess.run([sys.executable, script2], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ [PIPELINE] 消融 {ab} 运行失败，退出流水线。")
        sys.exit(e.returncode)

    # 归档 late_fusion
    target_log_dir = os.path.join(base_log_dir, f"Ablation_{ab}")
    os.makedirs(target_log_dir, exist_ok=True)
    for log_file in glob.glob(os.path.join(base_log_dir, "dmc_*.txt")):
        if os.path.isfile(log_file):
            shutil.move(log_file, os.path.join(target_log_dir, os.path.basename(log_file)))

    target_ckpt_dir = os.path.join(base_ckpt_dir, f"Ablation_{ab}")
    os.makedirs(target_ckpt_dir, exist_ok=True)
    for ckpt_file in glob.glob(os.path.join(base_ckpt_dir, "dmc_dq_roberta_SPATIAL*.pth")):
        if os.path.isfile(ckpt_file):
            shutil.move(ckpt_file, os.path.join(target_ckpt_dir, os.path.basename(ckpt_file)))
    print(f"✅ [PIPELINE] {ab} 的日志和权重已成功归档！")

    # 清理收尾
    if "ABLATION_TYPE" in os.environ:
        del os.environ["ABLATION_TYPE"]

    print(f"\n🎉 [PIPELINE] 恭喜！断点接力与后续实验均已无缝完成！")


if __name__ == "__main__":
    main()