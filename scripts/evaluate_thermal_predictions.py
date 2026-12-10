"""dynamics evaluation 统一入口：单步、长时 rollout，或一键统计/绘图/报告与追溯验证。"""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from benchmark.paths import resolve_path
from evaluators.prediction import evaluate_one_step
from evaluators.rollout import evaluate_thermal_rollouts


def main():
    """只加载已有检查点，不在测试集训练或选参。"""
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='configs/experiments/thermal_rollout_evaluation.yaml')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--stage', choices=['one_step', 'rollout', 'all', 'reproduce'], default='one_step')
    args = parser.parse_args()
    if args.stage == 'reproduce':
        from scripts.run_dynamics_evaluation_pipeline import reproduce
        reproduce(resolve_path(ROOT, args.config),device=args.device)
        return
    if args.stage in ('one_step', 'all'):
        evaluate_one_step(resolve_path(ROOT, args.config), root=ROOT, device=args.device)
    if args.stage in ('rollout', 'all'):
        evaluate_thermal_rollouts(resolve_path(ROOT, args.config), root=ROOT, device=args.device)


if __name__ == '__main__':
    main()
