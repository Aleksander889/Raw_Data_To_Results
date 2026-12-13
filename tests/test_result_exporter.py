import json
from pathlib import Path

import pandas as pd
import pytest

from src.dataset import DatasetAnalyzer
from src.models import ModelEvaluator
from src.utils.result_exporter import ResultExporter


@pytest.fixture
def exporter(tmp_path: Path) -> ResultExporter:
    return ResultExporter(output_dir=tmp_path)


def test_create_output_directory(
    tmp_path: Path,
) -> None:
    output_dir = tmp_path / "tables"

    assert not output_dir.exists()

    ResultExporter(output_dir=output_dir)

    assert output_dir.is_dir()


@pytest.mark.parametrize("include_index", [True, False])
def test_export_dataframe(
    exporter: ResultExporter,
    analyzer: DatasetAnalyzer,
    include_index: bool,
) -> None:
    dataframe = analyzer.class_distribution().to_frame(name="count")

    filename = "class_distribution.csv"

    file_path = exporter.export_dataframe(
        dataframe=dataframe,
        filename=filename,
        include_index=include_index,
    )

    assert file_path == exporter.output_dir / filename
    assert file_path.is_file()

    actual = pd.read_csv(
        file_path,
        index_col=0 if include_index else None,
    )

    expected = dataframe if include_index else dataframe.reset_index(drop=True)

    pd.testing.assert_frame_equal(actual, expected)


def test_export_metrics(
    exporter: ResultExporter,
    evaluator: ModelEvaluator,
) -> None:
    metrics = evaluator.get_evaluation_summary()
    filename = "evaluation_summary.json"

    file_path = exporter.export_metrics(
        metrics=metrics,
        filename=filename,
    )

    assert file_path == exporter.output_dir / filename
    assert file_path.is_file()

    actual = json.loads(file_path.read_text(encoding="utf-8"))

    assert actual == metrics


def test_export_text(
    exporter: ResultExporter,
    evaluator: ModelEvaluator,
) -> None:
    content = evaluator.get_classification_report()
    filename = "classification_report.txt"

    file_path = exporter.export_text(
        content=content,
        filename=filename,
    )

    assert file_path == exporter.output_dir / filename
    assert file_path.is_file()

    assert file_path.read_text(encoding="utf-8") == content
