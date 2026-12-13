TEST_SIZE: float = 0.2
RANDOM_STATE: int = 42
TARGET_COLUMN: str = "cls"
CV_FOLDS: int = 5
SCORING: str = "f1_macro"
MODEL_SCORING: dict[str, str] = {
    SCORING: SCORING,
    "accuracy": "accuracy",
}

MODEL_REFIT_METRIC: str = SCORING
