from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib import ticker

from src.core.logger import get_logger

logger = get_logger(__name__)

TRUE_PARAMETERS: dict[str, float] = {
    'q': 400_000.0,
    'alpha': 4_000.0,
}


def setup_plot_style() -> None:
    sns.set_theme(style='whitegrid')
    plt.rcParams.update(
        {
            'font.sans-serif': 'DejaVu Sans',
            'axes.edgecolor': '#cccccc',
            'axes.linewidth': 0.8,
        }
    )


def load_and_aggregate(session_dir: Path) -> pd.DataFrame:
    csv_files = sorted(session_dir.glob('run_*.csv'))
    if not csv_files:
        raise FileNotFoundError(f'No run_*.csv files found in: {session_dir}')

    df = pd.concat((pd.read_csv(f) for f in csv_files), ignore_index=True)
    aggregated_path = session_dir / 'aggregated_results.csv'
    df.to_csv(aggregated_path, index=False)

    logger.info(
        'Aggregated %d rows from %d files -> %s',
        len(df), len(csv_files), aggregated_path,
    )
    return df


def _compute_robust_ylim(
    df: pd.DataFrame,
    y_col: str,
    margin: float = 0.25,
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
        errorbar=('pi', 50),
        marker='o',
        ax=ax,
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
    ax.set_ylim(*_compute_robust_ylim(plot_df, 'fitness'))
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
        errorbar=('pi', 50),
        marker='o',
        ax=ax,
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
    ax.set_ylim(*_compute_robust_ylim(plot_df, 'mae'))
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
            errorbar=('pi', 50),
            marker='o',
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
        ax.set_ylim(*_compute_robust_ylim(plot_df, col))
        ax.set_title(
            f'{title}{title_suffix}',
            fontsize=11,
            fontweight='bold',
            pad=10,
        )
        ax.set_xlabel('Evaluations', fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.legend(title='Algorithm', frameon=True, facecolor='white', framealpha=0.9)
        ax.set_ylim(*_compute_robust_ylim(plot_df, col, reference=true_val))
        fig.tight_layout()
        fig.savefig(output_dir / f'{col}_vs_evaluations.png')
        plt.close(fig)

    logger.info('Plots saved to: %s', output_dir)


def plot_ihcp_benchmarks(df: pd.DataFrame, output_dir: Path) -> None:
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

    setup_plot_style()

    for noise_level, noise_df in df.groupby('ihcp_noise', sort=True):
        noise_val = float(noise_level)
        _plot_noise_subset(
            noise_df,
            output_dir / f'noise_{noise_val:g}',
            noise_level=noise_val,
        )