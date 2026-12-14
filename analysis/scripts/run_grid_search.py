import argparse
import shutil
from datetime import datetime
from itertools import product
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LogNorm

from src.core.common import CONFIGS_DIR, ROOT_DIR, get_latest_session_dir
from src.core.config import GridSearchConfig, OptimizerGridSpec, load_config
from src.core.logger import get_logger
from src.core.runner import ExperimentTask, run_batch

logger = get_logger(__name__)


def _read_cfg_params(cfg_path: Path, target_params: list[str]) -> dict[str, float]:
    if not cfg_path.exists():
        return {}

    normalized_targets = {
        p.replace('.', '-').replace('_', '-'): p for p in target_params
    }
    params: dict[str, float] = {}

    for line in cfg_path.read_text(encoding='utf-8').splitlines():
        clean_line = line.split('#', 1)[0].strip()
        key, sep, val = clean_line.partition('=')
        if sep:
            norm_key = key.strip().replace('.', '-').replace('_', '-')
            if norm_key in normalized_targets:
                params[normalized_targets[norm_key]] = float(val.strip())

    return params


def load_raw_results(session_dir: Path, cfg: GridSearchConfig) -> pd.DataFrame:
    csv_files = sorted(session_dir.glob('run_*.csv'))
    if not csv_files:
        raise FileNotFoundError(f'No run_*.csv files found in: {session_dir}')

    all_target_params = sorted(
        {param for opt in cfg.optimizers.values() for param in opt.active_params}
    )

    frames: list[pd.DataFrame] = []
    for csv_path in csv_files:
        part = pd.read_csv(csv_path)
        cfg_params = _read_cfg_params(csv_path.with_suffix('.cfg'), all_target_params)
        for key, val in cfg_params.items():
            part[key] = val
        frames.append(part)

    raw_df = pd.concat(frames, ignore_index=True)
    raw_df.to_csv(session_dir / 'aggregated_results.csv', index=False)
    logger.info('Loaded %d total runs from %d files', len(raw_df), len(csv_files))
    return raw_df


def _resolve_color_bounds(
    series: pd.Series, vmin: float | None, vmax: float | None
) -> tuple[float, float]:
    positive = series[series > 0]
    if positive.empty:
        return 1e-6, 1.0

    low = vmin if vmin is not None else max(float(positive.quantile(0.02)), 1e-12)
    high = vmax if vmax is not None else float(positive.quantile(0.98))
    if high <= low:
        high = low * 10.0
    return low, high


def _plot_1d_curve(
    grouped_df: pd.DataFrame,
    output_dir: Path,
    problem: str,
    opt_name: str,
    opt_spec: OptimizerGridSpec,
) -> None:
    x_param = opt_spec.x.param
    plot_df = grouped_df.sort_values(x_param)
    x_vals = plot_df[x_param].astype(float)
    y_vals = plot_df['fitness'].astype(float)

    fig, ax = plt.subplots(figsize=(6.5, 4.2), dpi=300, constrained_layout=True)
    ax.plot(x_vals, y_vals, marker='o', linewidth=1.6, markersize=6, color='#440154')

    if (y_vals > 0).all():
        ax.set_yscale('log')

    ax.set_xticks(x_vals)
    ax.set_xticklabels([f'{v:g}' for v in x_vals])
    ax.set_title(
        f'{opt_name.upper()} - {problem}',
        fontsize=11.5,
        fontweight='bold',
    )
    ax.set_xlabel(x_param, fontsize=10)
    ax.set_ylabel('Best Fitness', fontsize=10)

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f'grid_search_{opt_name}_{problem}_curve.png'
    fig.savefig(plot_path, bbox_inches='tight')
    plt.close(fig)

    logger.info('Saved 1D curve -> %s', plot_path)


def _plot_heatmap(
    grouped_df: pd.DataFrame,
    output_dir: Path,
    problem: str,
    opt_name: str,
    opt_spec: OptimizerGridSpec,
    vmin: float | None,
    vmax: float | None,
) -> None:
    if opt_spec.y is None:
        _plot_1d_curve(grouped_df, output_dir, problem, opt_name, opt_spec)
        return

    low, high = _resolve_color_bounds(grouped_df['fitness'], vmin, vmax)
    plot_df = grouped_df.copy()
    plot_df['fitness'] = plot_df['fitness'].clip(lower=low, upper=high)

    x_param = opt_spec.x.param
    y_param = opt_spec.y.param
    z_param = opt_spec.z.param if opt_spec.z else None
    z_values = sorted(plot_df[z_param].unique()) if z_param else [None]
    n_cols = len(z_values)

    fig, axes = plt.subplots(
        1, n_cols, figsize=(5.0 * n_cols, 4.8), dpi=300, constrained_layout=True
    )
    if n_cols == 1:
        axes = [axes]

    norm = LogNorm(vmin=low, vmax=high)
    fig.suptitle(
        f'{opt_name.upper()} - {problem}',
        fontsize=12,
        fontweight='bold',
    )

    for idx, z_val in enumerate(z_values):
        ax = axes[idx]

        if z_param is not None:
            df_slice = plot_df[plot_df[z_param] == z_val]
            ax.set_title(f'{z_param} = {z_val:g}', fontsize=10.5)
        else:
            df_slice = plot_df

        heatmap_data = df_slice.pivot(
            index=y_param, columns=x_param, values='fitness'
        )[::-1]
        heatmap_data.index = heatmap_data.index.astype(float).round(4)
        heatmap_data.columns = heatmap_data.columns.astype(float).round(4)

        sns.heatmap(
            heatmap_data,
            annot=False,
            cmap='plasma',
            ax=ax,
            norm=norm,
            cbar=False,
        )

        ax.set_xlabel(x_param, fontsize=10)
        ax.set_ylabel(y_param if idx == 0 else '', fontsize=10)

    sm = ScalarMappable(norm=norm, cmap='plasma')
    sm.set_array([])
    fig.colorbar(sm, ax=axes, fraction=0.02, pad=0.02, label='Best Fitness')

    output_dir.mkdir(parents=True, exist_ok=True)
    plot_path = output_dir / f'grid_search_{opt_name}_{problem}_heatmaps.png'
    fig.savefig(plot_path, bbox_inches='tight')
    plt.close(fig)

    logger.info('Saved heatmap -> %s', plot_path)


def generate_artifacts(
    raw_df: pd.DataFrame, session_dir: Path, cfg: GridSearchConfig
) -> None:
    sns.set_theme(style='whitegrid')
    plt.rcParams.update(
        {
            'font.sans-serif': 'DejaVu Sans',
            'axes.edgecolor': '#cccccc',
            'axes.linewidth': 0.8,
        }
    )

    problem_bounds = {
        p.name: (
            p.vmin if p.vmin is not None else cfg.vmin,
            p.vmax if p.vmax is not None else cfg.vmax,
        )
        for p in cfg.problems
    }

    artifacts_dir = session_dir / 'artifacts'
    summary_frames: list[pd.DataFrame] = []

    for opt_name, opt_spec in cfg.optimizers.items():
        opt_df = raw_df[raw_df['algorithm'] == opt_name]
        if opt_df.empty:
            continue

        group_cols = ['problem', *opt_spec.active_params]
        grouped = (
            opt_df.groupby(group_cols, sort=True)['fitness']
            .agg(
                fitness='median',
                fitness_iqr=lambda s: float(s.quantile(0.75) - s.quantile(0.25)),
                fitness_mean='mean',
                fitness_best='min',
                n_runs='count',
            )
            .reset_index()
        )
        grouped.insert(0, 'algorithm', opt_name)
        summary_frames.append(grouped)

        for problem, prob_grouped in grouped.groupby('problem', sort=True):
            problem_name = str(problem)
            vmin, vmax = problem_bounds.get(problem_name, (cfg.vmin, cfg.vmax))
            _plot_heatmap(
                grouped_df=prob_grouped,
                output_dir=artifacts_dir,
                problem=problem_name,
                opt_name=opt_name,
                opt_spec=opt_spec,
                vmin=vmin,
                vmax=vmax,
            )

    if summary_frames:
        summary_path = session_dir / 'grid_search_aggregated.csv'
        pd.concat(summary_frames, ignore_index=True).to_csv(summary_path, index=False)
        logger.info('Saved aggregated grid summary -> %s', summary_path)


def build_tasks(session_dir: Path, cfg: GridSearchConfig) -> list[ExperimentTask]:
    tasks: list[ExperimentTask] = []
    task_idx = 1

    for prob in cfg.problems:
        for opt_name, opt_spec in cfg.optimizers.items():
            axes_values = [axis.resolve_values() for axis in opt_spec.axes]

            for combo in product(*axes_values):
                param_overrides = {
                    **opt_spec.params,
                    **dict(zip(opt_spec.active_params, combo, strict=True)),
                }

                n_solutions = int(param_overrides.pop('n_solutions', prob.n_solutions))
                max_evaluations = int(
                    param_overrides.pop('max_evaluations', prob.max_evaluations)
                )

                if opt_name == 'gtoa' and (n_solutions < 4 or n_solutions % 2 != 0):
                    raise ValueError(
                        f'GTOA requires an even n_solutions >= 4 (got {n_solutions})'
                    )

                tasks.append(
                    ExperimentTask(
                        session_dir=session_dir,
                        run_id=f'{task_idx:04d}',
                        problem=prob.name,
                        algorithm=opt_name,
                        n_solutions=n_solutions,
                        max_evaluations=max_evaluations,
                        seed=cfg.seed,
                        n_runs=cfg.n_runs,
                        problem_params=prob.params,
                        hyperparams=param_overrides,
                        quiet=True,
                    )
                )
                task_idx += 1

    return tasks


def main() -> None:
    parser = argparse.ArgumentParser(
        description='YAML-driven parallel hyperparameter grid search'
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
            get_latest_session_dir('grid_search')
            if args.plot_only == 'latest'
            else Path(args.plot_only).resolve()
        )
        logger.info('Plot-only mode for session: %s', session_dir)
        cfg = load_config(session_dir / 'config.yaml', GridSearchConfig)
    else:
        if not args.config:
            parser.error('--config is required unless --plot-only is specified')

        cfg_path = CONFIGS_DIR / args.config
        cfg = load_config(cfg_path, GridSearchConfig)

        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        session_dir = (ROOT_DIR / 'results' / f'grid_search_{timestamp}').resolve()
        session_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(cfg_path, session_dir / 'config.yaml')
        logger.info('Session directory: %s (config: %s)', session_dir, cfg_path.name)

        tasks = build_tasks(session_dir, cfg)
        logger.info('Executing %d grid search configurations...', len(tasks))
        run_batch(tasks, workers=args.workers)

    raw_df = load_raw_results(session_dir, cfg)
    generate_artifacts(raw_df, session_dir, cfg)


if __name__ == '__main__':
    main()
