import subprocess
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.core.common import EXE_PATH
from src.core.logger import get_logger

logger = get_logger(__name__)

DEFAULT_HYPERPARAMS: dict[str, Any] = {
    'aco.locality': 0.3,
    'aco.evaporation': 0.85,
    'aoa.c1': 2.0,
    'aoa.c2': 6.0,
    'aoa.c3': 2.0,
    'aoa.c4': 0.5,
    'cs.pa': 0.25,
    'pso.inertia': 0.7,
    'pso.c1': 1.5,
    'pso.c2': 1.5,
    'rcga.crossover_rate': 0.8,
    'rcga.mutation_rate': 0.1,
    'sca.a': 2.0,
    'sca.r3_max': 2.0,
}


@dataclass(frozen=True)
class ExperimentTask:
    session_dir: Path
    run_id: str
    problem: str
    algorithm: str
    n_solutions: int
    max_evaluations: int
    seed: int = 0
    n_runs: int = 10
    problem_params: dict[str, Any] = field(default_factory=dict)
    hyperparams: dict[str, Any] = field(default_factory=dict)
    quiet: bool = True


def write_config(config_path: Path, task: ExperimentTask) -> None:
    merged_hyperparams = {**DEFAULT_HYPERPARAMS, **task.hyperparams}

    lines = [
        f'session_dir = {task.session_dir}',
        f'run_id = {task.run_id}',
        f'seed = {task.seed}',
        f'n_runs = {task.n_runs}',
        f'verbose = {"false" if task.quiet else "true"}',
        '',
        f'problem = {task.problem}',
        *(f'{k} = {v}' for k, v in task.problem_params.items()),
        '',
        f'algorithm = {task.algorithm}',
        f'n_solutions = {task.n_solutions}',
        f'max_evaluations = {task.max_evaluations}',
        '',
        *(f'{k} = {v}' for k, v in merged_hyperparams.items()),
    ]
    config_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def execute_task(task: ExperimentTask) -> None:
    cfg_path = task.session_dir / f'run_{task.run_id}.cfg'
    log_path = task.session_dir / f'run_{task.run_id}.log'
    write_config(cfg_path, task)

    cmd = [str(EXE_PATH), str(cfg_path)]

    if task.quiet:
        result = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, check=True
        )
    else:
        with open(log_path, 'w', encoding='utf-8') as log_file:
            result = subprocess.run(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True, check=True
            )

    if result.returncode != 0:
        if task.quiet and result.stdout:
            log_path.write_text(result.stdout, encoding='utf-8')
        raise RuntimeError(
            f'[{task.algorithm.upper()}] FAILED run_{task.run_id} (code {result.returncode}). '
            f'Details: {log_path.name}'
        )


def run_batch(tasks: list[ExperimentTask], workers: int | None = None) -> None:
    if not EXE_PATH.exists():
        raise FileNotFoundError(f'Executable not found: {EXE_PATH}')

    logger.info('Queued %d tasks...', len(tasks))
    start_time = time.perf_counter()

    with ProcessPoolExecutor(max_workers=workers) as executor:
        futures = {executor.submit(execute_task, t): t for t in tasks}

        with tqdm(
            total=len(tasks),
            desc='Benchmarking',
            ncols=80,
            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt}',
        ) as pbar:
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as exc:
                    logger.error(exc)
                    executor.shutdown(wait=False, cancel_futures=True)
                    raise
                pbar.update()

    minutes, seconds = divmod(int(time.perf_counter() - start_time), 60)
    logger.info('Experiments finished in %dm %ds', minutes, seconds)
