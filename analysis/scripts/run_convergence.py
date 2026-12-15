import argparse
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.core.common import (
    CONFIGS_DIR,
    RESULTS_DIR,
    get_latest_session_dir,
)
from src.core.config import ConvergenceConfig, load_config
from src.core.logger import get_logger
from src.core.runner import ExperimentTask, run_batch

logger = get_logger(__name__)

RUN_PATTERN = re.compile(r'--- Run (\d+) / \d+ ---')
ITER_PATTERN = re.compile(
    r'Evals:\s*(\d+)\s*\|\s*Fitness:\s*([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)'
)


def _read_cfg_metadata(cfg_path: Path) -> dict[str, str]:
    meta: dict[str, str] = {}
    for line in cfg_path.read_text(encoding='utf-8').splitlines():
        key, sep, value = line.partition('=')
        if sep:
            meta[key.strip()] = value.strip()
    return meta


def parse_log_file(log_path: Path) -> pd.DataFrame:
    meta = _read_cfg_metadata(log_path.with_suffix('.cfg'))
    problem = meta.get('problem', 'unknown')
    algorithm = meta.get('algorithm', 'unknown')
    n_solutions = int(meta.get('n_solutions', 0))
    max_evaluations = int(meta.get('max_evaluations', 0))

    rows: list[dict[str, Any]] = []
    run_idx = 0

    for line in log_path.read_text(encoding='utf-8').splitlines():
        if run_match := RUN_PATTERN.search(line):
            run_idx = int(run_match.group(1))
        elif iter_match := ITER_PATTERN.search(line):
            rows.append(
                {
                    'problem': problem,
                    'algorithm': algorithm,
                    'n_solutions': n_solutions,
                    'max_evaluations': max_evaluations,
                    'run': run_idx,
                    'evaluations': int(iter_match.group(1)),
                    'fitness': float(iter_match.group(2)),
                }
            )

    if not rows:
        raise ValueError(f'No iteration entries found in log: {log_path}')

    return pd.DataFrame(rows)


def load_and_aggregate_logs(session_dir: Path) -> pd.DataFrame:
    log_files = sorted(session_dir.glob('run_*.log'))
    if not log_files:
        raise FileNotFoundError(f'No run_*.log files found in: {session_dir}')

    df = pd.concat((parse_log_file(f) for f in log_files), ignore_index=True)
    aggregated_path = session_dir / 'convergence_history.csv'
    df.to_csv(aggregated_path, index=False)

    logger.info(
        'Parsed %d iteration rows from %d logs -> %s',
        len(df),
        len(log_files),
        aggregated_path,
    )
    return df


def _export_summary_table(df: pd.DataFrame, output_dir: Path) -> None:
    final_df = (
        df.sort_values('evaluations')
        .groupby(['algorithm', 'run'], as_index=False)
        .last()
    )

    rows: list[dict[str, Any]] = []
    for algo, grp in final_df.groupby('algorithm', sort=True):
        q25, med, q75 = grp['fitness'].quantile([0.25, 0.5, 0.75])
        rows.append(
            {
                'algorithm': str(algo),
                'n_runs': len(grp),
                'evaluations': int(grp['evaluations'].median()),
                'fitness_median': float(med),
                'fitness_iqr': float(q75 - q25),
                'fitness_mean': float(grp['fitness'].mean()),
                'fitness_best': float(grp['fitness'].min()),
            }
        )

    pd.DataFrame(rows).to_csv(output_dir / 'convergence_summary.csv', index=False)


def _plot_problem_subset(df: pd.DataFrame, output_dir: Path, problem: str) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_df = df.assign(fitness=df['fitness'].clip(lower=1e-6, upper=10.0))
    algos = sorted(plot_df['algorithm'].unique())

    g = sns.relplot(
        data=plot_df,
        x='evaluations',
        y='fitness',
        col='algorithm',
        col_order=algos,
        col_wrap=min(3, len(algos)),
        hue='algorithm',
        hue_order=algos,
        units='run',
        estimator=None,
        kind='line',
        lw=0.6,
        alpha=0.25,
        clip_on=False,
        legend=False,
        height=3.0,
        aspect=1.3,
    )

    for algo, ax in g.axes_dict.items():
        wide = (
            plot_df[plot_df['algorithm'] == algo]
            .pivot(index='evaluations', columns='run', values='fitness')
            .ffill()
        )
        ax.plot(
            wide.index,
            wide.median(axis=1),
            color=ax.lines[0].get_color(),
            lw=1.6,
            clip_on=False,
        )

    g.set(
        yscale='log',
        ylim=(1e-6, 10.0),
        xlabel='Evaluations',
        ylabel='Best Fitness',
    )
    g.set_titles('{col_name}')
    g.figure.suptitle(f'Convergence Curve — {problem}', y=1.02)
    g.savefig(output_dir / 'fitness_vs_evaluations.png', dpi=300, bbox_inches='tight')
    plt.close(g.figure)

    _export_summary_table(df, output_dir)
    logger.info('Convergence plot saved to: %s', output_dir)


def generate_artifacts(df: pd.DataFrame, output_dir: Path) -> None:
    sns.set_theme(style='whitegrid', rc={'lines.linewidth': 1.0})

    for problem, problem_df in df.groupby('problem', sort=True):
        problem_name = str(problem)
        _plot_problem_subset(
            problem_df,
            output_dir / problem_name,
            problem=problem_name,
        )


def build_tasks(session_dir: Path, cfg: ConvergenceConfig) -> list[ExperimentTask]:
    tasks: list[ExperimentTask] = []
    task_idx = 1

    for prob in cfg.problems:
        for opt_name, hyperparams in cfg.optimizers.items():
            tasks.append(
                ExperimentTask(
                    session_dir=session_dir,
                    run_id=f'{task_idx:03d}',
                    seed=cfg.seed,
                    n_runs=cfg.n_runs,
                    problem=prob.name,
                    algorithm=opt_name,
                    n_solutions=prob.n_solutions,
                    max_evaluations=prob.max_evaluations,
                    problem_params=prob.params,
                    hyperparams=hyperparams,
                    quiet=False,
                )
            )
            task_idx += 1

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description='YAML-driven trajectory convergence tracking pipeline'
    )
    parser.add_argument(
        '--config',
        type=str,
        default=None,
        help='Path to YAML config relative to configs/',
    )
    parser.add_argument('--workers', type=int, default=None, help='Parallel workers')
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
            get_latest_session_dir('convergence')
            if args.plot_only == 'latest'
            else Path(args.plot_only).resolve()
        )
        logger.info('Plot-only mode for session: %s', session_dir)
    else:
        if not args.config:
            parser.error('--config is required unless --plot-only is specified')

        cfg_path = CONFIGS_DIR / args.config
        cfg = load_config(cfg_path, ConvergenceConfig)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_dir = (RESULTS_DIR / f'convergence_{timestamp}').resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg_path, session_dir / 'config.yaml')
        logger.info('Session directory: %s (config: %s)', session_dir, cfg_path.name)

        tasks = build_tasks(session_dir, cfg)
        logger.info('Executing %d convergence tasks...', len(tasks))
        run_batch(tasks, workers=args.workers)

    df = load_and_aggregate_logs(session_dir)
    generate_artifacts(df, session_dir / 'artifacts')


if __name__ == '__main__':
    main()
