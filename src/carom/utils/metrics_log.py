"""Per-iteration metrics to TensorBoard and a CSV that tolerates new columns."""
# AI-generated with Claude Code (Claude Opus 5.5), directed by Henry Bao. See ATTRIBUTION.md.

import csv
from pathlib import Path

from torch.utils.tensorboard import SummaryWriter


def _parse_row(row: dict[str, str]) -> dict[str, float]:
    """One CSV row as floats by column, without its empty cells."""
    values = {}
    for key, value in row.items():
        if value != "":
            values[key] = float(value)
    return values


class MetricsLogger:
    """Writes ``metrics.csv`` (column ``it`` first) and TensorBoard scalars.

    An existing ``metrics.csv`` in ``run_dir`` is read back, so a resumed run keeps its rows.
    """

    def __init__(self, run_dir: Path) -> None:
        self.path = Path(run_dir) / "metrics.csv"
        self.writer = SummaryWriter(str(Path(run_dir) / "tb"))
        self.columns: list[str] = ["it"]
        self.rows: list[dict[str, float]] = []
        if self.path.exists():
            with self.path.open() as f:
                reader = csv.DictReader(f)
                self.columns = list(reader.fieldnames or ["it"])
                # one dict per CSV row; empty cells (missing values) are left out
                rows = []
                for row in reader:
                    rows.append(_parse_row(row))
                self.rows = rows

    def log(self, it: int, metrics: dict[str, float]) -> None:
        """Record one iteration."""
        row = {"it": float(it)}
        for key, value in metrics.items():
            row[key] = float(value)
        # keys that are not a CSV column yet
        new_cols = []
        for key in row:
            if key not in self.columns:
                new_cols.append(key)
        self.columns.extend(new_cols)
        self.rows.append(row)
        for k, v in metrics.items():
            self.writer.add_scalar(k, float(v), it)
        # The first row or a new column needs a new header: rewrite the file; else append a row.
        if new_cols or len(self.rows) == 1:
            self._rewrite()
        else:
            with self.path.open("a", newline="") as f:
                csv.DictWriter(f, fieldnames=self.columns).writerow(row)

    def _rewrite(self) -> None:
        """Write the header and every row (missing values stay empty)."""
        with self.path.open("w", newline="") as f:
            csv_writer = csv.DictWriter(f, fieldnames=self.columns)
            csv_writer.writeheader()
            csv_writer.writerows(self.rows)

    def close(self) -> None:
        """Flush TensorBoard."""
        self.writer.flush()
        self.writer.close()
