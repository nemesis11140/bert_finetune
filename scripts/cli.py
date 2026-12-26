"""命令行入口：训练 / 反讽微调 / 评估 / 启动服务。

用法:
    uv run python scripts/cli.py train                        # 训练（自动存档 + 产出模型）
    uv run python scripts/cli.py train --report               # 基础训练并分组评估
    uv run python scripts/cli.py finetune-irony --help        # 反讽微调和融合参数
    uv run python scripts/cli.py train --replot runs/<时间戳>  # 只重绘曲线，不训练
    uv run python scripts/cli.py evaluate                     # 用测试集评估指定模型
    uv run python scripts/cli.py evaluate --interactive       # 交互式逐条预测
    uv run python scripts/cli.py serve                        # 启动服务
    uv run python scripts/cli.py serve --host 0.0.0.0 --port 8000
"""
import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))


def cmd_train(args) -> None:
    if args.report:
        from dianping_sentiment.training_report import train_with_report

        train_with_report(args.config)
        return
    if args.replot:
        from dianping_sentiment.train import replot_from_metrics

        replot_from_metrics(os.path.join(args.replot, "metrics.json"))
        return
    from dianping_sentiment.train import main

    main(args.config, resume_from_checkpoint=args.resume_from_checkpoint)


def cmd_irony(args) -> None:
    from dianping_sentiment.finetune_irony import run

    run(config=args.config, source_model=args.source_model, output=args.output,
        epochs=args.epochs, learning_rate=args.learning_rate,
        blend_from=args.blend_from, blend_alpha=args.blend_alpha)


def cmd_evaluate(args) -> None:
    from dianping_sentiment.evaluate import main

    main(args.config, args.model_dir, args.interactive)


def cmd_serve(args) -> None:
    # 命令行参数优先级最高，写进环境变量后由 load_config 统一处理
    if args.host:
        os.environ["DS_HOST"] = args.host
    if args.port is not None:
        os.environ["DS_PORT"] = str(args.port)

    from dianping_sentiment.config import load_config
    from dianping_sentiment.service import serve

    serve(load_config(args.config))


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = argparse.ArgumentParser(
        prog="cli.py", description="大众点评客户评价情感分析",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例:\n"
            "  uv run python scripts/cli.py train\n"
            "  uv run python scripts/cli.py evaluate --interactive\n"
            "  uv run python scripts/cli.py serve --port 8000\n"
        ),
    )
    parser.add_argument("--config", default=None, help="配置文件路径（默认用仓库根目录的 config.yaml）")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("train", help="基础微调，可选分组评估")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--report", action="store_true", help="检查固定 CSV 划分，训练后按数据来源评估")
    mode.add_argument("--replot", metavar="RUN_DIR", help="只重绘该 run 的曲线，不训练")
    mode.add_argument("--resume-from-checkpoint", metavar="PATH", help="从已有 checkpoint 恢复训练")
    p.set_defaults(func=cmd_train)

    p = sub.add_parser("finetune-irony", help="反讽增量微调或融合候选模型权重")
    p.add_argument("--source-model", type=Path, help="基础微调模型目录，默认使用服务配置")
    p.add_argument("--output", type=Path, help="新输出目录，默认在模型根目录下创建 irony_candidate")
    p.add_argument("--epochs", type=int, default=3, help="增量训练轮数（默认 3）")
    p.add_argument("--learning-rate", type=float, default=5e-6, help="增量学习率（默认 5e-6）")
    p.add_argument("--blend-from", type=Path, help="从候选目录加载权重做融合，跳过增量训练")
    p.add_argument("--blend-alpha", type=float, default=.65, help="融合时的候选权重占比（默认 0.65）")
    p.set_defaults(func=cmd_irony)

    p = sub.add_parser("evaluate", help="评估模型")
    p.add_argument("--model-dir", default=None, help="模型目录，默认按 DS_MODEL_DIR / config.yaml 解析")
    p.add_argument("--interactive", action="store_true", help="交互式逐条预测")
    p.set_defaults(func=cmd_evaluate)

    p = sub.add_parser("serve", help="启动推理服务")
    p.add_argument("--host", default=None, help="监听地址，覆盖配置")
    p.add_argument("--port", type=int, default=None, help="监听端口，覆盖配置")
    p.set_defaults(func=cmd_serve)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
