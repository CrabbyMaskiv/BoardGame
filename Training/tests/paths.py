from pathlib import Path

TRAINING_ROOT = Path(__file__).resolve().parents[1]
KERNEL_ROOT = TRAINING_ROOT.parent / 'Kernel'
FIXTURES = Path(__file__).resolve().parent / 'fixtures'
TEST_OUTPUT = TRAINING_ROOT / 'artifacts' / 'tests'
TEST_OUTPUT.mkdir(parents=True, exist_ok=True)
