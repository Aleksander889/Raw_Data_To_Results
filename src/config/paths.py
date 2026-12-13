from pathlib import Path

# Root directory
BASE_DIR = Path(__file__).resolve().parents[2]


# Sub-directories
DATA_DIR: Path = BASE_DIR / "data"
SRC_DIR: Path = BASE_DIR / "src"
RESULTS_DIR: Path = BASE_DIR / "results"
TESTS_DIR: Path = BASE_DIR / "tests"

# Src sub-directories
CONFIG_DIR: Path = SRC_DIR / "config"
DATASET_DIR: Path = SRC_DIR / "dataset"
EXPERIMENTS_DIR: Path = SRC_DIR / "experiments"
MODELS_DIR: Path = SRC_DIR / "models"
PREPROCESSING_DIR: Path = SRC_DIR / "preprocessing"
SCHEMAS_DIR: Path = SRC_DIR / "schemas"
UTILS_DIR: Path = SRC_DIR / "utils"
VISUALIZATION_DIR: Path = SRC_DIR / "visualization"

# Results sub-directories
FIGURES_DIR: Path = RESULTS_DIR / "figures"
TABLES_DIR: Path = RESULTS_DIR / "tables"

# Tests sub-directories
TEST_DATA_DIR: Path = TESTS_DIR / "test_data"

# Files
DATA_FILE: Path = DATA_DIR / "chronic_kidney_disease.arff"
TEST_DATA: Path = TEST_DATA_DIR / "test_data.txt"
