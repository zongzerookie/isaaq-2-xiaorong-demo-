import os
import subprocess
import sys
import shutil
import glob
#停电了再次恢复

def main():
    base_log_dir = "train_result"
    base_ckpt_dir = "checkpoints"

    print("🚀 [POWER OUTAGE RECOVERY] 停电抢修模式启动，极速接力最后阶段...")

    ab = "late_fusion"
    print(f"\n{'=' * 80}")
    print(f"🔥 [RECOVERY] 正在收尾消融变体: {ab}")
    print(f"{'=' * 80}")

    # 1. 注入环境变量：告诉底层模型当前是 Late Fusion，并且只跑 NN
    os.environ["ABLATION_TYPE"] = ab
    os.environ["RESUME_ONLY_NN"] = "1"

    script2 = os.path.join("train_run", "dmc_run_training-2.py")

    # 2. 直接运行第二阶段 (脚本内部会自动过滤掉 IR 和 NSP)
    try:
        print(f"▶️ [PIPELINE] 正在执行: {script2} (仅恢复 NN)")
        subprocess.run([sys.executable, script2], check=True)
    except subprocess.CalledProcessError as e:
        print(f"❌ [PIPELINE] 消融 {ab} 运行失败，退出流水线。")
        sys.exit(e.returncode)

    # 3. 运行完毕后，进行最终归档
    # 此时 checkpoints/ 和 train_result/ 下积累了断电前跑完的 UNFROZEN, IR, NSP，
    # 以及刚刚跑完的 NN。我们将它们一次性打包移动到对应的文件夹！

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

    print(f"✅ [PIPELINE] {ab} 的所有日志和权重（含断电前留存的文件）已完美合并归档！")

    # 清除环境变量
    if "ABLATION_TYPE" in os.environ:
        del os.environ["ABLATION_TYPE"]
    if "RESUME_ONLY_NN" in os.environ:
        del os.environ["RESUME_ONLY_NN"]

    print(f"\n🎉 [PIPELINE] 恭喜！大功告成，所有的消融实验终于全部跑完了！")


if __name__ == "__main__":
    main()