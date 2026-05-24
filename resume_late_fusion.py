import os
import subprocess
import sys
import shutil
import glob

#找例子把双重消融中断了，这个在接上，前两个Ablation_no_q_guide和Ablation_no_v_guide已经跑完了，late_fusion运行到nsp一不小心终止了实验，
def main():
    ab = "late_fusion"
    base_log_dir = "train_result"
    base_ckpt_dir = "checkpoints"

    print(f"🚀 [RECOVERY MODE] 恢复中断的消融实验: {ab}...")

    # 1. 注入消融结构环境变量
    os.environ["ABLATION_TYPE"] = ab

    # 2. 【核心】注入跳过第一阶段 IR 的指令 (因为断电前已经跑完了)
    os.environ["SKIP_IR_PHASE1"] = "1"

    script1 = os.path.join("train_run", "dmc_run_training.py")
    script2 = os.path.join("train_run", "dmc_run_training-2.py")

    try:
        print(f"\n{'=' * 80}")
        print(f"▶️ [PIPELINE] 正在继续执行阶段 1 (自动跳过已完成的 UNFROZEN IR): {script1}")
        print(f"{'=' * 80}")
        subprocess.run([sys.executable, script1], check=True)

        # 3. 阶段 1 跑完后，立刻清除跳过 IR 的指令！
        # 因为阶段 2 (冻结版) 的 IR 是还没跑的，必须完整运行！
        if "SKIP_IR_PHASE1" in os.environ:
            del os.environ["SKIP_IR_PHASE1"]

        print(f"\n{'=' * 80}")
        print(f"▶️ [PIPELINE] 正在执行阶段 2 (完整运行 Frozen 版本的 IR, NSP, NN): {script2}")
        print(f"{'=' * 80}")
        subprocess.run([sys.executable, script2], check=True)

    except subprocess.CalledProcessError as e:
        print(f"❌ [PIPELINE] 消融 {ab} 接力运行失败，退出流水线。")
        sys.exit(e.returncode)

    # ==========================================================
    # 4. 完美归档 (连同断电前跑完的 IR 也会被一并收纳进文件夹)
    # ==========================================================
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

    print(f"✅ [PIPELINE] {ab} 的日志和权重已成功归档（包含中断前保留的 IR 权重）！")

    # 清理环境变量
    if "ABLATION_TYPE" in os.environ:
        del os.environ["ABLATION_TYPE"]

    print(f"\n🎉 [PIPELINE] 恭喜！接力任务圆满完成，所有消融实验现已全部结束！")


if __name__ == "__main__":
    main()