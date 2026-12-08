"""uof.cli —— 命令行入口包（契约 §4/§5）。

    python -m uof.cli.train --config configs/smoke.yaml             训练 -> results/<run_id>/model.pt
    python -m uof.cli.eval  --config configs/smoke.yaml --checkpoint results/<run_id>/model.pt
                                                                    评测 -> results/<run_id>/eval.json
    python -m uof.cli.smoke --config configs/smoke.yaml             train+eval 一体 -> results/smoke_<ts>/report.{md,json}

共享小工具见 uof.cli.common；评测主函数 evaluate() 在 uof.cli.eval（smoke 复用）。
"""

__version__ = "0.1.0"