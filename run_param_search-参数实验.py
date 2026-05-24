import os
import subprocess
import sys
import shutil
import glob
#参数实验

def run_cmd(cmd_list, env=None):
    try:
        subprocess.run(cmd_list, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print(f"❌ [错误] 运行失败，退出码: {e.returncode}")
        sys.exit(e.returncode)


def archive_results(param_name, param_val):
    """归档日志并自动删除权重释放空间"""
    base_log_dir = "train_result"
    base_ckpt_dir = "checkpoints"
    folder_name = f"ParamAnalysis_{param_name}_{param_val}"

    target_log_dir = os.path.join(base_log_dir, folder_name)
    os.makedirs(target_log_dir, exist_ok=True)

    # 1. 移动日志
    for log_file in glob.glob(os.path.join(base_log_dir, "*.txt")):
        if any(x in log_file for x in ["training", "dmc_", "ndq_"]):
            shutil.move(log_file, os.path.join(target_log_dir, os.path.basename(log_file)))

    # 2. 阅后即焚：删除冗余权重
    for ckpt_file in glob.glob(os.path.join(base_ckpt_dir, "*.pth")):
        if "dmc_dq_roberta_SPATIAL_" in ckpt_file or "tmc_ndq_" in ckpt_file:
            if "UNFROZEN" not in ckpt_file:
                os.remove(ckpt_file)
                print(f"  🗑️ [空间释放] 已删除权重: {os.path.basename(ckpt_file)}")

    print(f"✅ 参数 {param_name}={param_val} 实验已完成并归档。")


def main():
    print("🚀 [PIPELINE] 启动极速参数分析 (策略限制：仅 IR | 周期限制：2 Epochs)...")

    my_env = os.environ.copy()
    my_env["FAST_EPOCHS"] = "1"
    my_env["ONLY_IR"] = "1"  # 告诉子脚本只跑 IR

    # --- 实验 1: 视觉参数 c ---
    c_values = ["0", "1", "2", "3", "4"]
    script2 = os.path.join("train_run", "dmc_run_training-2.py")

    print("\n" + "=" * 60 + "\n🔬 分析空间上下文宽度 c (D-MC | IR Only)\n" + "=" * 60)
    for c in c_values:
        print(f"\n▶️ 测试 PARAM_C = {c}")
        my_env["PARAM_C"] = c
        run_cmd([sys.executable, script2], env=my_env)
        archive_results("C", c)
    if "PARAM_C" in my_env: del my_env["PARAM_C"]

    # --- 实验 2: 视觉参数 alpha ---
    alpha_values = ["0.01", "0.05", "0.1", "0.2", "0.5"]
    print("\n" + "=" * 60 + "\n🔬 分析视觉融合权重 alpha (D-MC | IR Only)\n" + "=" * 60)
    for a in alpha_values:
        print(f"\n▶️ 测试 PARAM_ALPHA = {a}")
        my_env["PARAM_ALPHA"] = a
        run_cmd([sys.executable, script2], env=my_env)
        archive_results("Alpha", a)
    if "PARAM_ALPHA" in my_env: del my_env["PARAM_ALPHA"]

    # --- 实验 3: 文本层数 L ---
    l_values = ["1", "2", "3", "4", "5"]
    print("\n" + "=" * 60 + "\n🔬 分析图层数 L (T-MC | IR Only)\n" + "=" * 60)
    for l in l_values:
        print(f"\n▶️ 测试 PARAM_L = {l}")
        my_env["PARAM_L"] = l
        # 直接运行核心训练脚本，仅针对 IR
        cmd = [sys.executable, "tqa_ndq_mc.py", "-r", "IR", "-e", "2"]
        run_cmd(cmd, env=my_env)
        archive_results("L", l)
    if "PARAM_L" in my_env: del my_env["PARAM_L"]

    print(f"\n🎉 [PIPELINE] 所有参数分析实验已光速完成！")


if __name__ == "__main__":
    main()