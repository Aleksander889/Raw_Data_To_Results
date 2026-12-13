import matplotlib
import pandas as pd

matplotlib.use("Agg")

from src.config.paths import (
    DATA_FILE,
    FIGURES_DIR,
    TABLES_DIR,
)
from src.dataset import (
    DatasetAnalyzer,
    DatasetCleaner,
    DatasetLoader,
    DatasetSplitter,
)
from src.experiments import PreprocessingExperiment
from src.models import (
    ModelEvaluator,
    ModelTrainer,
)
from src.utils import ResultExporter
from src.visualization import (
    DatasetPlotter,
    ModelPlotter,
)


def print_header(
    title: str,
    width: int = 70,
) -> None:
    print()
    print("*" * width)
    print(title.center(width, "*"))
    print("*" * width)
    print()


def main() -> None:

    # --------------------------------------------------
    # 1. Load dataset
    # --------------------------------------------------

    print_header("Loading Dataset")

    loader = DatasetLoader(
        file_path=DATA_FILE,
    )

    print(f"Dataset shape: {loader.pd_dataframe.shape}")

    # --------------------------------------------------
    # 2. Split dataset
    # --------------------------------------------------

    print_header("Splitting Dataset")

    splitter = DatasetSplitter(
        dataframe=loader.pd_dataframe,
    )

    print(f"Training dataset: {splitter.X_train.shape}")
    print(f"Testing dataset: {splitter.X_test.shape}")

    # --------------------------------------------------
    # 3. Exploratory Data Analysis
    # --------------------------------------------------

    print_header("Analyzing Training Dataset")

    analyzer = DatasetAnalyzer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )

    print(f"Missing values: {analyzer.count_missing_values()}")

    print(f"Missing percentage: {analyzer.missing_percentage():.2f}%")

    print(f"Invalid values: {analyzer.count_invalid_values()}")

    print(f"Duplicates: {analyzer.count_duplicates()}")

    print("\nClass distribution:")
    print(analyzer.class_distribution())

    # --------------------------------------------------
    # 4. Clean training data for EDA
    # --------------------------------------------------

    print_header("Cleaning Training Dataset")

    cleaner = DatasetCleaner()

    cleaned_training_data = cleaner.clean(
        dataframe=splitter.X_train,
    )

    print(f"Cleaned training data: {cleaned_training_data.shape}")

    # --------------------------------------------------
    # 5. Generate dataset figures
    # --------------------------------------------------

    print_header("Generating Dataset Figures")

    dataset_plotter = DatasetPlotter(
        analyzer=analyzer,
        output_dir=FIGURES_DIR,
    )

    dataset_plotter.plot_all(
        cleaned_data=cleaned_training_data,
    )

    # --------------------------------------------------
    # 6. Train models
    # --------------------------------------------------

    print_header("Training Models")

    trainer = ModelTrainer(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
    )

    model_results = trainer.train()

    model_summary = trainer.get_model_summary()

    print(model_summary.to_string(index=False))

    # --------------------------------------------------
    # 7. Preprocessing experiments
    # --------------------------------------------------

    print_header("Running Preprocessing Experiments")

    experiment = PreprocessingExperiment(
        X_train=splitter.X_train,
        y_train=splitter.y_train,
        model_results=model_results,
    )

    experiment.run()

    experiment_summary = experiment.get_experiment_summary()

    print(experiment_summary.to_string(index=False))

    # --------------------------------------------------
    # 8. Select final model
    # --------------------------------------------------

    print_header("Selecting Final Model")

    best_model = trainer.get_best_model()

    print(best_model.named_steps["classifier"])

    # --------------------------------------------------
    # 9. Evaluate final model
    # --------------------------------------------------

    print_header("Evaluating Final Model")

    evaluator = ModelEvaluator(
        model=best_model,
        X_test=splitter.X_test,
        y_test=splitter.y_test,
    )

    evaluation_summary = evaluator.get_evaluation_summary()

    confusion_matrix = evaluator.get_confusion_matrix()

    classification_report = evaluator.get_classification_report()

    misclassified = evaluator.get_misclassified_observations()

    for metric, score in evaluation_summary.items():
        print(f"{metric}: {score:.6f}")

    print("\nConfusion matrix:")
    print(confusion_matrix)

    print("\nClassification report:")
    print(classification_report)

    print(f"\nMisclassified observations: {len(misclassified)}")

    print(misclassified.to_string())

    # --------------------------------------------------
    # 10. Generate model figures
    # --------------------------------------------------

    print_header("Generating Model Figures")

    model_plotter = ModelPlotter(
        output_dir=FIGURES_DIR,
    )

    model_plotter.plot_all(
        model_summary=model_summary,
        experiment_summary=experiment_summary,
        confusion_matrix=confusion_matrix,
        evaluation_summary=evaluation_summary,
    )

    # --------------------------------------------------
    # 11. Export results
    # --------------------------------------------------

    print_header("Exporting Results")

    exporter = ResultExporter(
        output_dir=TABLES_DIR,
    )

    missing_values = pd.DataFrame(
        {
            "count": analyzer.count_missing_per_column(),
            "percentage": (analyzer.missing_percentage_per_column()),
        }
    )

    class_distribution = pd.DataFrame(
        {
            "count": analyzer.class_distribution(),
            "percentage": (analyzer.class_distribution_percentage()),
        }
    )

    exporter.export_dataframe(
        dataframe=missing_values,
        filename="missing_values.csv",
        include_index=True,
    )

    exporter.export_dataframe(
        dataframe=class_distribution,
        filename="class_distribution.csv",
        include_index=True,
    )

    exporter.export_dataframe(
        dataframe=analyzer.descriptive_statistics(),
        filename="descriptive_statistics.csv",
        include_index=True,
    )

    exporter.export_dataframe(
        dataframe=analyzer.count_invalid_per_column().to_frame(
            name="invalid_count",
        ),
        filename="invalid_values.csv",
        include_index=True,
    )

    exporter.export_dataframe(
        dataframe=model_summary,
        filename="model_summary.csv",
    )

    exporter.export_dataframe(
        dataframe=experiment_summary,
        filename="preprocessing_experiments.csv",
    )

    exporter.export_dataframe(
        dataframe=confusion_matrix,
        filename="confusion_matrix.csv",
        include_index=True,
    )

    exporter.export_dataframe(
        dataframe=misclassified,
        filename="misclassified_observations.csv",
        include_index=True,
    )

    exporter.export_metrics(
        metrics=evaluation_summary,
        filename="evaluation_summary.json",
    )

    exporter.export_text(
        content=classification_report,
        filename="classification_report.txt",
    )

    # --------------------------------------------------
    # 12. Completion
    # --------------------------------------------------

    print_header("Execution Completed")

    print(f"Figures saved to: {FIGURES_DIR}")
    print(f"Tables saved to: {TABLES_DIR}")


if __name__ == "__main__":
    main()
