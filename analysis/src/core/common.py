from pathlib import Path

import pandas as pd

from src.core.logger import get_logger

logger = get_logger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT_DIR / 'results'
CONFIGS_DIR = ROOT_DIR / 'analysis' / 'configs'
EXE_PATH = ROOT_DIR / 'solver' / 'out' / 'build' / 'x64-Release' / 'optimizer.exe'

OPTIMIZERS = ['aco', 'aoa', 'cs', 'gtoa', 'gwo', 'pso', 'rcga', 'sca']


def get_latest_session_dir(prefix: str) -> Path:
    sessions = sorted(d for d in RESULTS_DIR.glob(f'{prefix}_*') if d.is_dir())
    if not sessions:
        raise FileNotFoundError(f'No {prefix}_* session directories found in: {RESULTS_DIR}')
    return sessions[-1]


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

def compute_ylim(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    margin: float = 0.1,
    reference: float | None = None,
) -> tuple[float, float]:
    group_medians = df.groupby(['algorithm', x_col])[y_col].median()
    y_min = float(group_medians.min())
    y_max = float(group_medians.max())

    if reference is not None:
        y_min = min(y_min, reference)
        y_max = max(y_max, reference)

    span = max(y_max - y_min, abs(y_max) * 0.01, 1e-6)
    return y_min - margin * span, y_max + margin * span
