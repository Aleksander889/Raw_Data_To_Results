import json
from pathlib import Path

import pandas as pd

from src.config.paths import TABLES_DIR


class ResultExporter:
    def __init__(
        self,
        output_dir: Path = TABLES_DIR,
    ) -> None:
        self.output_dir = output_dir

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    def export_dataframe(
        self,
        dataframe: pd.DataFrame,
        filename: str,
        include_index: bool = False,
    ) -> Path:
        file_path = self.output_dir / filename

        dataframe.to_csv(
            path_or_buf=file_path,
            index=include_index,
            encoding="utf-8",
        )

        return file_path

    def export_metrics(
        self,
        metrics: dict[str, float],
        filename: str,
    ) -> Path:
        file_path = self.output_dir / filename

        content = json.dumps(
            metrics,
            indent=4,
            ensure_ascii=False,
        )

        file_path.write_text(
            content,
            encoding="utf-8",
        )

        return file_path

    def export_text(
        self,
        content: str,
        filename: str,
    ) -> Path:
        file_path = self.output_dir / filename

        file_path.write_text(
            content,
            encoding="utf-8",
        )

        return file_path
