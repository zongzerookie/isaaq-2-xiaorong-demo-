import os
import subprocess
import sys
import shutil
import glob


def main():
    # 定义你要跑的三个消融类型
    ablations = ["no_q_guide", "no_v_guide", "late_fusion"]

    base_log_dir = "train_result"
    base_ckpt_dir = "checkpoints"

    print("🚀 [PIPELINE] 启动跨模态双重引导检索机制的自动化消融实验...")

    for ab in ablations:
        print(f"\n{'=' * 80}")
        print(f"🔥 [PIPELINE] 当前正在运行消融变体: {ab}")
        print(f"{'=' * 80}")

        # 1. 注入环境变量，拨动 new_model.py 里的开关
        os.environ["ABLATION_TYPE"] = ab

        # 2. 精确指定 train_run 文件夹下的两个训练脚本
        script1 = os.path.join("train_run", "dmc_run_training.py")
        script2 = os.path.join("train_run", "dmc_run_training-2.py")

        try:
            # 先跑解冻版 (阶段 1)
            print(f"▶️ [PIPELINE] 正在执行: {script1}")
            subprocess.run([sys.executable, script1], check=True)

            # 再跑冻结版 (阶段 2)
            print(f"▶️ [PIPELINE] 正在执行: {script2}")
            subprocess.run([sys.executable, script2], check=True)

        except subprocess.CalledProcessError as e:
            print(f"❌ [PIPELINE] 消融 {ab} 运行失败，退出流水线。")
            sys.exit(e.returncode)

        # ---------------------------------------------------------
        # 3. 归档日志：转移到 train_result/Ablation_X/
        # ---------------------------------------------------------
        target_log_dir = os.path.join(base_log_dir, f"Ablation_{ab}")
        os.makedirs(target_log_dir, exist_ok=True)

        for log_file in glob.glob(os.path.join(base_log_dir, "dmc_*.txt")):
            if os.path.isfile(log_file):
                shutil.move(log_file, os.path.join(target_log_dir, os.path.basename(log_file)))
        print(f"✅ [PIPELINE] 日志已成功归档至: {target_log_dir}")

        # ---------------------------------------------------------
        # 4. 归档权重：转移到 checkpoints/Ablation_X/
        # ---------------------------------------------------------
        target_ckpt_dir = os.path.join(base_ckpt_dir, f"Ablation_{ab}")
        os.makedirs(target_ckpt_dir, exist_ok=True)

        # 注意匹配规则：dmc_dq_roberta_SPATIAL*.pth
        for ckpt_file in glob.glob(os.path.join(base_ckpt_dir, "dmc_dq_roberta_SPATIAL*.pth")):
            if os.path.isfile(ckpt_file):
                shutil.move(ckpt_file, os.path.join(target_ckpt_dir, os.path.basename(ckpt_file)))
        print(f"✅ [PIPELINE] 权重已成功归档至: {target_ckpt_dir}")

    # 清除环境变量，防止影响后续代码运行
    if "ABLATION_TYPE" in os.environ:
        del os.environ["ABLATION_TYPE"]

    print(f"\n🎉 [PIPELINE] 所有消融实验全部运行完毕！")


if __name__ == "__main__":
    main()