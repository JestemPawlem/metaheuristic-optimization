import argparse
from datetime import datetime
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from src.core.common import OPTIMIZERS, ROOT_DIR, get_latest_session_dir
from src.core.logger import get_logger
from src.ihcp.runner import ExperimentTask, run_batch
from src.ihcp.utils import TRUE_PARAMETERS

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


def _compute_ylim(
    df: pd.DataFrame,
    y_col: str,
    margin: float = 0.1,
    reference: float | None = None,
) -> tuple[float, float]:
    group_medians = df.groupby(['algorithm', 'n_evaluations'])[y_col].median()
    y_min = float(group_medians.min())
    y_max = float(group_medians.max())

    if reference is not None:
        y_min = min(y_min, reference)
        y_max = max(y_max, reference)

    span = max(y_max - y_min, abs(y_max) * 0.01, 1e-6)
    return y_min - margin * span, y_max + margin * span


def _extract_final_budget(df: pd.DataFrame) -> pd.DataFrame:
    max_evals_per_algo = df.groupby('algorithm')['n_evaluations'].transform('max')
    return df[df['n_evaluations'] == max_evals_per_algo].copy()


def _plot_final_budget_boxplots(
    final_df: pd.DataFrame, output_dir: Path, title_suffix: str
) -> None:
    algo_order = sorted(final_df['algorithm'].unique())

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)
    metric_specs = [
        ('fitness', 'Best Fitness', ticker.EngFormatter()),
        ('mae', 'MAE [K]', ticker.FormatStrFormatter('%.2f')),
    ]

    for ax, (col, ylabel, formatter) in zip(axes, metric_specs):
        sns.boxplot(
            data=final_df,
            x='algorithm',
            y=col,
            hue='algorithm',
            order=algo_order,
            palette='deep',
            legend=False,
            width=0.5,
            showfliers=False,
            linewidth=1.0,
            ax=ax,
        )
        ax.yaxis.set_major_formatter(formatter)
        ax.set_xlabel('Algorithm', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=10.5, fontweight='bold')

    fig.suptitle(
        f'Final Budget Distribution — Metrics{title_suffix}',
        fontsize=11.5,
        fontweight='bold',
    )
    fig.tight_layout()
    fig.savefig(output_dir / 'final_budget_metrics_boxplot.png')
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.2), dpi=300)
    param_specs = [
        (
            'q',
            'Heat Flux q [W/m²]',
            ticker.EngFormatter(),
            f'True q ({TRUE_PARAMETERS["q"]:,.0f})'.replace(',', ' '),
        ),
        (
            'alpha',
            'Heat Transfer Coeff. α [W/(m²·K)]',
            ticker.FormatStrFormatter('%.0f'),
            f'True α ({TRUE_PARAMETERS["alpha"]:,.0f})'.replace(',', ' '),
        ),
    ]

    for ax, (col, ylabel, formatter, ref_label) in zip(axes, param_specs):
        true_val = TRUE_PARAMETERS[col]
        sns.boxplot(
            data=final_df,
            x='algorithm',
            y=col,
            hue='algorithm',
            order=algo_order,
            palette='deep',
            legend=False,
            width=0.5,
            showfliers=False,
            linewidth=1.0,
            ax=ax,
        )
        ax.axhline(
            true_val,
            color='#333333',
            linestyle='--',
            linewidth=1.1,
            label=ref_label,
        )
        ax.yaxis.set_major_formatter(formatter)
        ax.set_xlabel('Algorithm', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=10.5, fontweight='bold')
        ax.legend(frameon=True, facecolor='white', framealpha=0.9)

    fig.suptitle(
        f'Final Budget Distribution — Identified Parameters{title_suffix}',
        fontsize=11.5,
        fontweight='bold',
    )
    fig.tight_layout()
    fig.savefig(output_dir / 'final_budget_params_boxplot.png')
    plt.close(fig)


def _export_summary_table(final_df: pd.DataFrame, output_dir: Path) -> None:
    rows: list[dict[str, float | int | str]] = []

    for algo, grp in final_df.groupby('algorithm', sort=True):
        row: dict[str, float | int | str] = {
            'algorithm': str(algo),
            'n_evaluations': int(grp['n_evaluations'].iloc[0]),
            'n_runs': len(grp),
        }

        for col in ('fitness', 'mae', 'q', 'alpha'):
            q25, med, q75 = grp[col].quantile([0.25, 0.5, 0.75])
            row[f'{col}_median'] = float(med)
            row[f'{col}_iqr'] = float(q75 - q25)
            row[f'{col}_mean'] = float(grp[col].mean())
            row[f'{col}_std'] = float(grp[col].std(ddof=1))

        row['fitness_best'] = float(grp['fitness'].min())
        row['mae_best'] = float(grp['mae'].min())

        for param, true_val in TRUE_PARAMETERS.items():
            med_val = float(grp[param].median())
            row[f'{param}_rel_err_pct'] = abs(med_val - true_val) / true_val * 100.0

        rows.append(row)

    summary_df = pd.DataFrame(rows)
    summary_df.to_csv(output_dir / 'summary_stats.csv', index=False)


def _plot_noise_subset(df: pd.DataFrame, output_dir: Path, noise_level: float) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    title_suffix = f' (noise = {noise_level:g})'

    plot_df = df.copy()
    plot_df['n_evaluations'] = (
        plot_df.groupby(['algorithm', 'n_solutions', 'n_iterations'])['n_evaluations']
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
        f'Best Fitness vs Fitness Evaluations{title_suffix}',
        fontsize=11,
        fontweight='bold',
        pad=10,
    )
    ax.set_xlabel('Evaluations', fontsize=10)
    ax.set_ylabel('Best Fitness', fontsize=10)
    ax.legend(title='Algorithm', frameon=True, facecolor='white', framealpha=0.9)
    ax.set_ylim(*_compute_ylim(plot_df, 'fitness'))
    fig.tight_layout()
    fig.savefig(output_dir / 'fitness_vs_evaluations.png')
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
    sns.lineplot(
        data=plot_df,
        x='n_evaluations',
        y='mae',
        hue='algorithm',
        estimator='median',
        errorbar=None,
        marker='o',
        ax=ax,
        linewidth=1.0,
    )
    ax.yaxis.set_major_formatter(ticker.FormatStrFormatter('%.2f'))
    ax.set_title(
        f'Mean Absolute Error (MAE) vs Evaluations{title_suffix}',
        fontsize=11,
        fontweight='bold',
        pad=10,
    )
    ax.set_xlabel('Evaluations', fontsize=10)
    ax.set_ylabel('MAE [K]', fontsize=10)
    ax.legend(title='Algorithm', frameon=True, facecolor='white', framealpha=0.9)
    ax.set_ylim(*_compute_ylim(plot_df, 'mae'))
    fig.tight_layout()
    fig.savefig(output_dir / 'mae_vs_evaluations.png')
    plt.close(fig)

    param_specs = [
        (
            'q',
            'Identified Heat Flux (q) vs Evaluations',
            'Heat Flux q [W/m²]',
            ticker.EngFormatter(),
            f'True q ({TRUE_PARAMETERS["q"]:,.0f} W/m²)'.replace(',', ' '),
        ),
        (
            'alpha',
            'Identified Heat Transfer Coefficient (α) vs Evaluations',
            'Heat Transfer Coefficient α [W/(m²·K)]',
            ticker.FormatStrFormatter('%.0f'),
            f'True α ({TRUE_PARAMETERS["alpha"]:,.0f} W/(m²·K))'.replace(',', ' '),
        ),
    ]

    for col, title, ylabel, formatter, ref_label in param_specs:
        true_val = TRUE_PARAMETERS[col]

        fig, ax = plt.subplots(figsize=(7.5, 4.5), dpi=300)
        sns.lineplot(
            data=plot_df,
            x='n_evaluations',
            y=col,
            hue='algorithm',
            estimator='median',
            errorbar=None,
            marker='o',
            ax=ax,
            linewidth=1.0,
        )
        ax.axhline(
            true_val,
            color='#333333',
            linestyle='--',
            linewidth=1.1,
            label=ref_label,
        )
        ax.yaxis.set_major_formatter(formatter)
        ax.set_title(
            f'{title}{title_suffix}',
            fontsize=11,
            fontweight='bold',
            pad=10,
        )
        ax.set_xlabel('Evaluations', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(title='Algorithm', frameon=True, facecolor='white', framealpha=0.9)
        ax.set_ylim(*_compute_ylim(plot_df, col, reference=true_val))
        fig.tight_layout()
        fig.savefig(output_dir / f'{col}_vs_evaluations.png')
        plt.close(fig)

    final_df = _extract_final_budget(plot_df)
    _plot_final_budget_boxplots(final_df, output_dir, title_suffix)
    _export_summary_table(final_df, output_dir)

    logger.info('Plots and summary saved to: %s', output_dir)


def generate_artifacts(df: pd.DataFrame, output_dir: Path) -> None:
    required = {
        'algorithm',
        'q',
        'alpha',
        'fitness',
        'mae',
        'n_evaluations',
        'n_solutions',
        'n_iterations',
        'ihcp_noise',
    }
    if not required.issubset(df.columns):
        raise ValueError(f'Missing required columns: {required - set(df.columns)}')

    sns.set_theme(style='whitegrid')

    for noise_level, noise_df in df.groupby('ihcp_noise', sort=True):
        if not isinstance(noise_level, (float, int)):
            raise TypeError(f'Unexpected noise level type, got {type(noise_level)}')
        noise_val = float(noise_level)
        _plot_noise_subset(
            noise_df,
            output_dir / f'noise_{noise_val:g}',
            noise_level=noise_val,
        )


def main() -> None:
    parser = argparse.ArgumentParser(
        description='End-to-end IHCP optimization & plotting pipeline'
    )
    parser.add_argument(
        '--optimizers', nargs='+', default=OPTIMIZERS, choices=OPTIMIZERS
    )
    parser.add_argument(
        '--n-runs', type=int, default=10, help='Repetitions per config (default: 10)'
    )
    parser.add_argument(
        '--noise-levels',
        nargs='+',
        type=float,
        default=[0.03],
        help='IHCP noise levels to benchmark (default: 0.03)',
    )
    parser.add_argument(
        '--seed', type=int, default=0, help='Base RNG seed (default: 0)'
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
            get_latest_session_dir('ihcp')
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
    generate_artifacts(df, session_dir / 'artifacts')


if __name__ == '__main__':
    main()
