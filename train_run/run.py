import subprocess
import sys
import os


def run_script(script_name):
    """
    运行指定的 Python 脚本
    """
    print(f"\n{'=' * 60}")
    print(f"[PIPELINE] 准备启动阶段: {script_name}")
    print(f"{'=' * 60}")

    if not os.path.exists(script_name):
        print(f"[错误] 找不到文件: {script_name}")
        sys.exit(1)

    try:
        # 使用当前环境的 python 解释器 (sys.executable) 运行目标脚本
        # check=True 表示如果脚本报错退出，会抛出 CalledProcessError 异常
        subprocess.run([sys.executable, script_name], check=True)

        print(f"\n{'=' * 60}")
        print(f"[PIPELINE] 阶段完成: {script_name} 成功执行完毕！")
        print(f"{'=' * 60}\n")

    except subprocess.CalledProcessError as e:
        print(f"\n{'!' * 60}")
        print(f"[PIPELINE 致命错误] {script_name} 运行失败，退出码: {e.returncode}")
        print("流水线已中断，后续脚本将不会执行。请检查上方报错信息。")
        print(f"{'!' * 60}\n")
        sys.exit(e.returncode)


if __name__ == "__main__":
    # 定义要按顺序执行的脚本列表
    scripts_to_run = [
        "dmc_run_training.py",  # 阶段1：Unfrozen 训练 (生成 IR, NSP, NN 的权重)
        "dmc_run_training-2.py"  # 阶段2：Frozen 训练 (生成 IR, NSP, NN 的权重)
    ]

    print(">>> 启动完整的视觉模块消融训练流水线 <<<")

    for script in scripts_to_run:
        run_script(script)

    print("\n🎉 恭喜！所有训练阶段 (Unfrozen + Frozen) 均已顺利执行完毕！")
    print("下一步：请前往 tqa_dq_ensembler.py 修改权重路径并进行最终评估。")