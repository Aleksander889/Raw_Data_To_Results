from src.schemas.models import ParameterGrid

KNN_PARAMS: ParameterGrid = {
    "classifier__n_neighbors": [3, 5, 7, 9, 11],
    "classifier__weights": ["uniform", "distance"],
    "classifier__p": [1, 2],
}

PERCEPTRON_PARAMS: ParameterGrid = {
    "classifier__penalty": [None, "l1", "l2"],
    "classifier__alpha": [0.0001, 0.001, 0.01],
    "classifier__eta0": [0.1, 1.0],
}

DECISION_TREE_PARAMS: ParameterGrid = {
    "classifier__max_depth": [3, 5, 10, None],
    "classifier__min_samples_split": [2, 5, 10],
    "classifier__criterion": ["gini", "entropy"],
}
