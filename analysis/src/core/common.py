from pathlib import Path

import pandas as pd

from src.core.logger import get_logger

logger = get_logger(__name__)

ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT_DIR / 'results'
EXE_PATH = ROOT_DIR / 'solver' / 'out' / 'build' / 'x64-Release' / 'optimizer.exe'

OPTIMIZERS = ['aco', 'aoa', 'cs', 'gwo', 'pso', 'rcga', 'sca']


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
