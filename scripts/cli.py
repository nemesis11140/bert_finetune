"""启动大众点评评论情感分析服务。"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(description="大众点评客户评价情感分析")
    parser.add_argument("--config", help="配置文件路径（默认用仓库根目录的 config.yaml）")
    commands = parser.add_subparsers(required=True)
    server = commands.add_parser("serve", help="启动推理服务")
    server.add_argument("--host", help="监听地址，覆盖配置")
    server.add_argument("--port", type=int, help="监听端口，覆盖配置")
    args = parser.parse_args()

    if args.host:
        os.environ["DS_HOST"] = args.host
    if args.port is not None:
        os.environ["DS_PORT"] = str(args.port)

    from dianping_sentiment.config import load_config
    from dianping_sentiment.service import serve

    serve(load_config(args.config))


if __name__ == "__main__":
    main()
