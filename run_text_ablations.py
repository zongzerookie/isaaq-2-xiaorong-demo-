import subprocess
import sys
import os
import time  # [新增] 引入时间模块
import datetime  # [新增] 引入日期时间模块，用于格式化输出


def run_cmd_and_log(cmd, log_file_path):
    """运行命令行指令，并同时将输出打印到控制台和写入日志文件"""
    print(f"\n[{' '.join(cmd)}]\n>>> 日志将保存至: {log_file_path}\n" + "=" * 50)
    with open(log_file_path, 'w', encoding='utf-8') as f:
        process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   universal_newlines=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            sys.stdout.write(line)  # 打印到屏幕 (保留进度条观感)
            sys.stdout.flush()
            f.write(line)  # 写入文件

        process.wait()
        if process.returncode != 0:
            raise subprocess.CalledProcessError(process.returncode, cmd)


def main():
    # [新增] 记录全局开始时间
    start_time = time.time()

    # 定义我们要跑的消融实验字典
    ablation_experiments = {
        # "Ours_Full": "none",  # 已注释掉，跳过满血版
        "Variant_D_NoGraph": "no_graph",
        "Variant_E_NoGNN": "no_gnn",
        "Variant_F_NoBias": "no_bias",
        "Variant_G_NoGAT": "no_gat"
    }

    retrieval_solvers = ['IR', 'NSP', 'NN']
    target_script = "tqa_ndq_mc.py"

    print("🚀 启动文本消融实验一键自动化管线 🚀")

    for exp_name, flag in ablation_experiments.items():
        print(f"\n" + "★" * 60)
        print(f"★ 开始执行消融变体: {exp_name} (Flag: {flag})")
        print("★" * 60)

        # 定义并创建专属文件夹
        result_dir = os.path.join("train_result", f"文本消融_{exp_name}")
        checkpoint_dir = os.path.join("checkpoints", f"文本消融_{exp_name}")

        os.makedirs(result_dir, exist_ok=True)
        os.makedirs(checkpoint_dir, exist_ok=True)

        for solver in retrieval_solvers:
            log_path = os.path.join(result_dir, f"{solver}_training_log.txt")

            # 构建命令行
            command = [
                sys.executable,
                target_script,
                "-r", solver,
                "--ablation", flag,
                "--save_dir", checkpoint_dir,
                "--save"
            ]

            try:
                run_cmd_and_log(command, log_path)
            except subprocess.CalledProcessError as e:
                print(f"\n[致命错误] {exp_name} 在执行 {solver} 时崩溃！中止运行。")
                sys.exit(1)
            except KeyboardInterrupt:
                print("\n[用户终止] 脚本已安全退出。")
                sys.exit(0)

    # ==========================================================
    # [新增] 计时结束与格式化输出
    # ==========================================================
    end_time = time.time()
    total_seconds = end_time - start_time
    # 将秒数转换为时:分:秒的格式
    formatted_time = str(datetime.timedelta(seconds=int(total_seconds)))

    print("\n" + "=" * 60)
    print("🎉 恭喜！所有文本消融实验（D, E, F, G）均已自动运行完毕！")
    print(f"⏱️  所有训练总耗时: {formatted_time}")
    print("=" * 60)


if __name__ == "__main__":
    main()