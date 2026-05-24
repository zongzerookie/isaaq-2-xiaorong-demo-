import subprocess
import sys
import os


def main():
    target_script = "pretrain_RACE_ndq.py"

    if not os.path.exists(target_script):
        print("=" * 60)
        print(f"[错误] 找不到预训练脚本: {target_script}")
        print("=" * 60)
        sys.exit(1)

    print("=" * 60)
    print(f"[*] 启动：RACE 全局预训练 (单次运行)")
    print(f"[*] 脚本：{target_script}")
    print("=" * 60)

    # 只需要跑一次即可，-r IR 仅用于满足代码参数检查
    command = [
        sys.executable,
        target_script,
        "-r", "IR",
        "--save"
    ]

    try:
        print("\n>>> 正在开始 RACE 预训练...\n")
        subprocess.run(command, check=True)
        print("\n<<< [成功] RACE 预训练已圆满完成！")

    except subprocess.CalledProcessError as e:
        print("\n" + "!" * 60)
        print(f"[致命错误] 预训练崩溃，退出码: {e.returncode}")
        print("!" * 60)
        sys.exit(1)
    except KeyboardInterrupt:
        print("\n[用户操作] 检测到 Ctrl+C，已安全停止预训练。")
        sys.exit(0)


if __name__ == "__main__":
    main()