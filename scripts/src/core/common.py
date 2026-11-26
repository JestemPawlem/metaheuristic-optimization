from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[3]
RESULTS_DIR = ROOT_DIR / 'results'
EXE_PATH = ROOT_DIR / 'solver' / 'out' / 'build' / 'x64-Release' / 'ihcp_optimizer.exe'

OPTIMIZERS = ['aco', 'aoa', 'cs', 'gwo', 'pso', 'rcga', 'sca']
