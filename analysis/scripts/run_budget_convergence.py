import argparse
import shutil
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from src.core.common import (
    CONFIGS_DIR,
    ROOT_DIR,
    compute_ylim,
    get_latest_session_dir,
)
from src.core.config import BudgetConvergenceConfig, load_config
from src.core.logger import get_logger
from src.core.runner import ExperimentTask, run_batch

logger = get_logger(__name__)


def load_and_aggregate(session_dir: Path) -> pd.DataFrame:
    csv_files = sorted(session_dir.glob('run_*.csv'))
    if not csv_files:
        raise FileNotFoundError(f'No run_*.csv files found in: {session_dir}')

    df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)
    aggregated_path = session_dir / 'aggregated_results.csv'
    df.to_csv(aggregated_path, index=False)

    logger.info(
        'Aggregated %d rows from %d files -> %s',
        len(df),
        len(csv_files),
        aggregated_path,
    )
    return df


def _extract_final_budget(df: pd.DataFrame) -> pd.DataFrame:
    max_evals_per_algo = df.groupby('algorithm')['n_evaluations'].transform('max')
    return df[df['n_evaluations'] == max_evals_per_algo].copy()


def _export_summary_table(final_df: pd.DataFrame, output_dir: Path) -> None:
    rows: list[dict[str, float | int | str]] = []

    for algo, grp in final_df.groupby('algorithm', sort=True):
        q25, med, q75 = grp['fitness'].quantile([0.25, 0.5, 0.75])
        rows.append(
            {
                'algorithm': str(algo),
                'n_evaluations': int(grp['n_evaluations'].iloc[0]),
                'n_runs': len(grp),
                'fitness_median': float(med),
                'fitness_iqr': float(q75 - q25),
                'fitness_mean': float(grp['fitness'].mean()),
                'fitness_std': float(grp['fitness'].std(ddof=1)),
                'fitness_best': float(grp['fitness'].min()),
            }
        )

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / 'summary_stats.csv', index=False)


def _plot_problem_subset(df: pd.DataFrame, output_dir: Path, problem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    legend_kwargs = {
        'title': 'Algorithm',
        'fontsize': 8,
        'title_fontsize': 8.5,
        'ncol': 2,
        'frameon': True,
        'facecolor': 'white',
        'framealpha': 0.9,
        'borderpad': 0.35,
        'labelspacing': 0.25,
        'handlelength': 1.4,
        'columnspacing': 0.8,
    }

    plot_df = df.copy()
    plot_df['n_evaluations'] = (
        plot_df.groupby(['algorithm', 'n_solutions', 'max_evaluations'])[
            'n_evaluations'
        ]
        .transform('mean')
        .round()
        .astype(int)
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    sns.lineplot(
        data=plot_df,
        x='n_evaluations',
        y='fitness',
        hue='algorithm',
        estimator='median',
        errorbar=None,
        marker='o',
        ax=ax,
        linewidth=1.0,
    )
    ax.yaxis.set_major_formatter(ticker.EngFormatter())
    ax.set_title(
        f'Budget Convergence Curve ({problem})',
        fontsize=11,
        fontweight='bold',
        pad=10,
    )
    ax.set_xlabel('Evaluations', fontsize=10)
    ax.set_ylabel('Best Fitness', fontsize=10)
    ax.legend(**legend_kwargs)
    ax.set_ylim(*compute_ylim(plot_df, 'n_evaluations', 'fitness'))
    fig.tight_layout()
    fig.savefig(output_dir / 'fitness_vs_evaluations.png')
    plt.close(fig)

    final_df = _extract_final_budget(plot_df)
    _export_summary_table(final_df, output_dir)

    logger.info('Plots and summary saved to: %s', output_dir)


def generate_artifacts(df: pd.DataFrame, output_dir: Path) -> None:
    required = {
        'problem',
        'algorithm',
        'fitness',
        'n_evaluations',
        'n_solutions',
        'max_evaluations',
    }
    if not required.issubset(df.columns):
        raise ValueError(f'Missing required columns: {required - set(df.columns)}')

    sns.set_theme(style='whitegrid')

    for problem, problem_df in df.groupby('problem', sort=True):
        problem_name = str(problem)
        _plot_problem_subset(
            problem_df,
            output_dir / problem_name,
            problem=problem_name,
        )


def build_tasks(
    session_dir: Path, cfg: BudgetConvergenceConfig, *, verbose: bool
) -> list[ExperimentTask]:
    tasks: list[ExperimentTask] = []
    task_idx = 1

    for prob in cfg.problems:
        budgets = prob.build_budgets()
        for opt_name, hyperparams in cfg.optimizers.items():
            for n_solutions, max_evaluations in budgets:
                tasks.append(
                    ExperimentTask(
                        session_dir=session_dir,
                        run_id=f'{task_idx:03d}',
                        seed=cfg.seed,
                        n_runs=cfg.n_runs,
                        problem=prob.name,
                        algorithm=opt_name,
                        n_solutions=n_solutions,
                        max_evaluations=max_evaluations,
                        problem_params=prob.params,
                        hyperparams=hyperparams,
                        quiet=not verbose,
                    )
                )
                task_idx += 1

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description='YAML-driven budget convergence optimization & plotting pipeline'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to YAML config relative to configs/',
    )
    parser.add_argument(
        '--workers', type=int, default=None, help='Parallel worker count'
    )
    parser.add_argument(
        '--verbose', action='store_true', help='Save full C++ stdout logs'
    )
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
            get_latest_session_dir('budget_convergence')
            if args.plot_only == 'latest'
            else Path(args.plot_only).resolve()
        )
        logger.info('Plot-only mode for session: %s', session_dir)
    else:
        if not args.config:
            parser.error('--config is required unless --plot-only is specified')

        cfg_path = CONFIGS_DIR / args.config
        cfg = load_config(cfg_path, BudgetConvergenceConfig)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_dir = (
            ROOT_DIR / 'results' / f'budget_convergence_{timestamp}'
        ).resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg_path, session_dir / 'config.yaml')
        logger.info('Session directory: %s (config: %s)', session_dir, cfg_path.name)

        tasks = build_tasks(session_dir, cfg, verbose=args.verbose)
        logger.info('Executing %d budget convergence tasks...', len(tasks))
        run_batch(tasks, workers=args.workers)

    df = load_and_aggregate(session_dir)
    generate_artifacts(df, session_dir / 'artifacts')


if __name__ == '__main__':
    main()
