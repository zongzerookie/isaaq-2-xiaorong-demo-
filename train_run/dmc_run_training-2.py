import subprocess
import sys
import os
import shlex


def run_command_and_tee(command, log_file_path, cwd):
    """
    执行一个 shell 命令，将其输出实时打印到 stdout，并同时写入日志文件。
    """

    header = f"""
{'=' * 80}
[RUNNER] 开始执行命令:
[RUNNER] {command}
[RUNNER] 工作目录: {cwd}
[RUNNER] 日志文件: {log_file_path}
{'=' * 80}
"""
    print(header)

    # 确保日志目录存在
    os.makedirs(os.path.dirname(log_file_path), exist_ok=True)

    # 将 "python" 替换为 sys.executable，并添加 -u (无缓冲) 标志
    if command.startswith("python "):
        command_list = [sys.executable, '-u'] + shlex.split(command[7:])
    else:
        command_list = shlex.split(command)

    return_code = -1  # 默认为失败

    try:
        # 1. 打开日志文件准备写入 (模式 'w' 会自动覆盖旧文件)
        with open(log_file_path, 'w', encoding='utf-8') as log_f:
            log_f.write(header + "\n")

            try:
                # 启动子进程
                process = subprocess.Popen(
                    command_list,
                    cwd=cwd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    bufsize=0  # 0=unbuffered (配合 -u 使用)
                )

                # --- 逐字节读取以捕获 \r ---
                line_buffer = b""

                if process.stdout:
                    # 循环读取 1 个字节，直到进程结束 (b'' 被返回)
                    for byte in iter(lambda: process.stdout.read(1), b''):
                        line_buffer += byte

                        # 检查是否遇到了行尾（\n 或 \r）
                        if byte == b'\n' or byte == b'\r':
                            # 解码并写入
                            line_str = line_buffer.decode('utf-8', errors='replace')

                            # 实时打印到控制台
                            sys.stdout.write(line_str)
                            sys.stdout.flush()

                            # 写入日志文件
                            log_f.write(line_str)
                            log_f.flush()

                            # 重置缓冲区
                            line_buffer = b""

                # 进程结束后，处理可能遗留在缓冲区的最后一行
                if line_buffer:
                    line_str = line_buffer.decode('utf-8', errors='replace')
                    sys.stdout.write(line_str)
                    sys.stdout.flush()
                    log_f.write(line_str)
                    log_f.flush()
                # -------------------------------------

                process.wait()
                return_code = process.returncode

            except Exception as e:
                error_msg = f"\n[RUNNER] 脚本执行失败: {e}\n"
                print(error_msg)
                log_f.write(error_msg)
                return_code = -1

    except IOError as e:
        error_msg = f"\n[RUNNER] 严重错误: 无法打开日志文件 {log_file_path}. 错误: {e}\n"
        print(error_msg)
        return_code = -1

    # 以追加模式 ('a') 重新打开它来写入页脚
    footer = f"""
{'=' * 80}
[RUNNER] 命令执行完毕，返回码: {return_code}
[RUNNER] 日志已保存到: {log_file_path}
{'=' * 80}
"""
    print(footer)

    try:
        with open(log_file_path, 'a', encoding='utf-8') as log_f_append:
            log_f_append.write(footer)
    except IOError as e:
        print(f"[RUNNER] 警告: 无法写入页脚到日志文件. {e}")

    return return_code


def main():
    # 1. 定义路径
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    log_dir = os.path.join(project_root, 'train_result')

    train_feats = "features_cache_nodes/adalogn_nodes_train.pt"
    val_feats = "features_cache_nodes/adalogn_nodes_val.pt"

    train_feats_abs = os.path.join(project_root, train_feats)
    val_feats_abs = os.path.join(project_root, val_feats)
    if not os.path.exists(train_feats_abs) or not os.path.exists(val_feats_abs):
        print(f"[RUNNER] 警告: 未找到特征文件:\n  {train_feats_abs}\n  {val_feats_abs}")
        print("[RUNNER] 请先运行 extract_features.py 生成特征，否则模型将以基线模式运行。")
    epoch_arg = " -e 2" if os.environ.get("FAST_EPOCHS") == "1" else ""

    # 2. 定义要运行的命令和对应的日志文件
    # 【修复】：把 {epoch_arg} 加到了 cmd 字符串的末尾
    commands_config = [
        {
            "cmd": f"python tqa_dq_mc.py -r IR -s --train_feats {train_feats} --val_feats {val_feats}{epoch_arg}",
            "logfile": os.path.join(log_dir, "dmc_IR_training.txt")
        },
        {
            "cmd": f"python tqa_dq_mc.py -r NSP -s --train_feats {train_feats} --val_feats {val_feats}{epoch_arg}",
            "logfile": os.path.join(log_dir, "dmc_NSP_training.txt")
        },
        {
            "cmd": f"python tqa_dq_mc.py -r NN -s --train_feats {train_feats} --val_feats {val_feats}{epoch_arg}",
            "logfile": os.path.join(log_dir, "dmc_NN_training.txt")
        }
    ]

    # =========================================================================
    # [新增] 全自动断点恢复控制：通过检测环境变量决定是否跳过 IR
    # =========================================================================
    if os.environ.get("ONLY_IR") == "1":
        print("\n[RUNNER] 🚀 收到指令：仅运行 IR 策略进行参数分析...")
        commands_config = [config for config in commands_config if "-r IR " in config["cmd"]]
    if os.environ.get("SKIP_IR_PHASE2") == "1":
        print("\n[RUNNER] ⚠️ 收到环境指令：SKIP_IR_PHASE2=1，自动跳过 IR 训练阶段！\n")
        # 过滤掉包含 "-r IR" 的命令，只保留 NSP 和 NN
        commands_config = [config for config in commands_config if "-r IR" not in config["cmd"]]
    # 【本次停电新增】：仅运行 NN 阶段
    if os.environ.get("RESUME_ONLY_NN") == "1":
        print("\n[RUNNER] ⚠️ 收到停电恢复指令：仅运行 NN 训练阶段，跳过 IR 和 NSP！\n")
        commands_config = [config for config in commands_config if "-r NN" in config["cmd"]]
    # =========================================================================

    # 3. 依次执行所有命令
    print(f"[RUNNER] 训练脚本启动... 项目根目录: {project_root}")
    for config in commands_config:
        return_code = run_command_and_tee(config["cmd"], config["logfile"], cwd=project_root)

        if return_code != 0:
            print(f"\n[RUNNER] 严重错误: 命令 '{config['cmd']}' 失败，返回码 {return_code}。")
            print("[RUNNER] 停止执行后续任务。请检查日志文件。")
            sys.exit(return_code)

    print("\n[RUNNER] 所有训练任务均已成功完成。")

if __name__ == "__main__":
    main()