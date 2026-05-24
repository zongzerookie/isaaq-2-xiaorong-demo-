import os
import subprocess
import sys
import shutil
import glob
#run_text_ablations没运行完毕

def run_cmd(cmd_list, env=None):
    try:
        subprocess.run(cmd_list, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print(f"❌ [错误] 运行失败，退出码: {e.returncode}")
        sys.exit(e.returncode)


def main():
    print("🚀 [PIPELINE] 启动极速补跑: w/o Graph Transformer (L=0)...")
    my_env = os.environ.copy()

    # 极速模式：强行设置为 2 个 Epoch
    my_env["FAST_EPOCHS"] = "1"

    # =========================================================
    # 仅补跑实验 1: w/o Graph Transformer (L=0)
    # =========================================================
    print("\n" + "=" * 60 + "\n🔬 正在运行: w/o Graph Transformer (L=0)\n" + "=" * 60)
    my_env["PARAM_L"] = "0"

    # 加上 -s (保存权重) 和 -e 2 (极速模式)
    for solver in ["IR", "NSP", "NN"]:
        run_cmd([sys.executable, "tqa_ndq_mc.py", "-r", solver, "-s", "-e", "2"], env=my_env)

    os.makedirs("checkpoints/Ablation_no_graph_transformer", exist_ok=True)

    # 【Bug 已修复】：将通配符改为 tmc_ndq_*.pth
    for f in glob.glob("checkpoints/tmc_ndq_*.pth"):
        shutil.move(f, os.path.join("checkpoints/Ablation_no_graph_transformer", os.path.basename(f)))

    print(f"\n🎉 补跑完美结束！Ablation_no_graph_transformer 的权重已安全落袋。")
    print(f"👉 现在你可以直接使用集成脚本，去测试这两个消融文件夹的最终准确率了！")


if __name__ == "__main__":
    main()