import argparse
from datetime import datetime
from itertools import product
from pathlib import Path

from src.core.common import OPTIMIZERS, ROOT_DIR
from src.core.logger import get_logger
from src.core.plots import load_and_aggregate, plot_ihcp_benchmarks
from src.core.runner import ExperimentTask, run_batch

logger = get_logger(__name__)


def get_latest_session_dir() -> Path:
    results_dir = ROOT_DIR / 'results'
    sessions = sorted(d for d in results_dir.glob('ihcp_*') if d.is_dir())
    if not sessions:
        raise FileNotFoundError(f'No ihcp_* session directories found in: {results_dir}')
    return sessions[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description='End-to-end IHCP optimization & plotting pipeline')
    parser.add_argument('--optimizers', nargs='+', default=OPTIMIZERS, choices=OPTIMIZERS)
    parser.add_argument('--n-runs', type=int, default=10, help='Repetitions per config (default: 10)')
    parser.add_argument(
        '--noise-levels',
        nargs='+',
        type=float,
        default=[0.03],
        help='IHCP noise levels to benchmark (default: 0.03)',
    )
    parser.add_argument('--seed', type=int, default=0, help='Base RNG seed (default: 0)')
    parser.add_argument('--workers', type=int, default=None, help='Parallel worker count')
    parser.add_argument('--verbose', action='store_true', help='Save full C++ stdout logs')
    parser.add_argument(
        '--plot-only',
        nargs='?',
        const='latest',
        default=None,
        help='Skip simulations and regenerate plots (pass session dir or omit for latest)',
    )
    args = parser.parse_args()

    if args.plot_only is not None:
        session_dir = (
            get_latest_session_dir()
            if args.plot_only == 'latest'
            else Path(args.plot_only).resolve()
        )
        logger.info('Plot-only mode for session: %s', session_dir)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_dir = (ROOT_DIR / 'results' / f'ihcp_{timestamp}').resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        logger.info('Session directory: %s', session_dir)

        configurations = [
            {'n_solutions': 8, 'n_iterations': 8},
            {'n_solutions': 12, 'n_iterations': 12},
            {'n_solutions': 16, 'n_iterations': 16},
            {'n_solutions': 20, 'n_iterations': 20},
            {'n_solutions': 24, 'n_iterations': 24},
        ]

        grid = product(args.noise_levels, args.optimizers, configurations)
        tasks = [
            ExperimentTask(
                session_dir=session_dir,
                run_id=f'{task_idx:03d}',
                seed=args.seed,
                n_runs=args.n_runs,
                problem='ihcp',
                algorithm=opt,
                n_solutions=cfg['n_solutions'],
                n_iterations=cfg['n_iterations'],
                problem_params={'ihcp.noise': noise_level},
                hyperparams={},
                quiet=not args.verbose,
            )
            for task_idx, (noise_level, opt, cfg) in enumerate(grid, start=1)
        ]

        run_batch(tasks, workers=args.workers)

    df = load_and_aggregate(session_dir)
    plot_ihcp_benchmarks(df, session_dir / 'artifacts')


if __name__ == '__main__':
    main()