# eval_report_generator.py Explained

This script turns the raw JSONL evaluation output into a readable HTML dashboard.

The file is not the evaluator itself; it is the presentation layer. It takes the trace-level results produced by `observability/rag_eval.py` and turns them into a compact report with summaries, agreement visuals, and a per-trace ledger.

---

## 1) Imports and setup

```python
from __future__ import annotations
```

- Enables forward references and modern annotation syntax.

```python
import argparse
import json
import os
from dataclasses import dataclass
from pathlib import Path
```

- `argparse` handles command-line arguments.
- `json` reads and writes JSON output.
- `os` reads environment variables.
- `Path` manages file paths.
- `dataclass` provides a clean config object.

```python
from dotenv import load_dotenv
```

- Loads `.env` values so report settings can be customized outside the source code.

---

## 2) The HTML template and embedded CSS

```python
TEMPLATE = r"""<meta charset="utf-8">
<title>__TITLE__</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
```

- `TEMPLATE` is a giant HTML string that contains all of the dashboard layout and styles.
- It includes:
  - summary metric cards
  - judge probability strips
  - agreement matrices
  - retrieval pass-rate bars
  - a per-trace table
- The CSS uses a clinical dashboard aesthetic with muted slate tones and accent colors.

This is a single-file report generator: instead of building separate HTML fragments in Python, it injects data into a prebuilt template.

---

## 3) Report config

```python
@dataclass(frozen=True)
class ReportConfig:
```

- Stores the input file, output file, title, eyebrow text, and routing band settings.

```python
    input_path: Path
    output_path: Path
    title: str
    eyebrow: str
    band_low: float
    band_high: float
```

These fields determine:

- where the raw JSONL file is read from
- where the HTML output is written
- the page title
- the report subtitle/eyebrow
- the probability band used for uncertainty routing

```python
    @classmethod
    def from_args(cls) -> "ReportConfig":
```

- Parses CLI arguments and environment values into a config object.

```python
        load_dotenv()
```

- Reads `.env` values so the report can use project-level defaults without changing code.

```python
        p = argparse.ArgumentParser(
            description="Build an HTML evaluation report from an eval_results JSONL file."
        )
```

- Sets up a command-line interface for the report script.

```python
p.add_argument(
    "input", nargs="?", default=os.getenv("RESULTS_PATH", "data/eval_results.jsonl")
)
p.add_argument("-o", "--output")
p.add_argument("--title", default=os.getenv("REPORT_TITLE", "Jev Judge Evaluation"))
```

- Accepts the input JSONL file and optional custom output path and title.
- Defaults come from environment variables when present.

```python
        p.add_argument(
            "--band-low", type=float, default=float(os.getenv("JEV_BAND_LOW", "0.2"))
        )
        p.add_argument(
            "--band-high", type=float, default=float(os.getenv("JEV_BAND_HIGH", "0.8"))
        )
```

- Adds the uncertainty band used by the report to mark borderline judge probabilities.

---

## 4) The output fields the report expects

```python
FIELDS = (
    "id",
    "trace_id",
    "retrieval_hit",
    "retrieval_rank",
    "jev_no_contradiction",
    "jev_no_contradiction_prob",
    "llm_no_contradiction",
    "llm_no_contradiction_rationale",
    "jev_coverage",
    "jev_coverage_prob",
    "llm_coverage",
    "llm_coverage_rationale",
)
```

- Defines the exact columns the HTML report expects to render.
- This is a contract between the evaluator and the HTML generator.
- It keeps the JSONL output strongly typed and consistent.

---

## 5) Loading raw evaluation rows

```python
class EvalReport:
    def __init__(self, config: ReportConfig) -> None:
        self.config = config
```

- Encapsulates the logic for reading the evaluation result file and rendering HTML.

```python
    def load(self) -> list[dict]:
        rows = [
            json.loads(line)
            for line in self.config.input_path.open(encoding="utf-8")
            if line.strip()
        ]
        return [{k: r.get(k) for k in FIELDS} for r in rows]
```

- Reads each JSON line from the results file.
- Filters out blank lines.
- Keeps only the fields in `FIELDS`, ensuring a consistent schema.

---

## 6) Intro text for the summary page

```python
    def intro(self, rows: list[dict]) -> str:
        scored = sum(1 for r in rows if r["jev_no_contradiction"] is not None)
        return (
            f"{len(rows)} traces in {self.config.input_path.name}, {scored} with judge output. "
            f"Each answer is scored by two Jev decision judges (no-contradiction, coverage) and two text judges on the same criteria. "
            f"Jev returns a probability; the pass threshold is 0.5 and the {self.config.band_low}-{self.config.band_high} band marks verdicts that would be routed for a second opinion."
        )
```

- Creates the short summary paragraph shown at the top of the report.
- Explains how many traces had judge output and what the band means.

---

## 7) Rendering the HTML document

```python
    def render(self, rows: list[dict]) -> str:
        return (
            TEMPLATE.replace(
                "__DATA__",
                json.dumps(rows, ensure_ascii=False, separators=(",", ":")).replace(
                    "</", "<\\/"
                ),
            )
            .replace("__TITLE__", self.config.title)
            .replace("__EYEBROW__", self.config.eyebrow)
            .replace("__INTRO__", self.intro(rows))
            .replace("__BAND_LOW__", str(self.config.band_low))
            .replace("__BAND_HIGH__", str(self.config.band_high))
        )
```

- Injects the JSON rows into the HTML template.
- Replaces placeholder tags like `__TITLE__`, `__EYEBROW__`, and `__INTRO__`.
- Escapes closing `</script>` sequences to avoid breaking the embedded JSON payload.

This is the key step that turns data into the dashboard HTML file.

---

## 8) Writing the final report

```python
    def run(self) -> Path:
        rows = self.load()
        self.config.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.config.output_path.write_text(self.render(rows), encoding="utf-8")
        print(f"{len(rows)} rows -> {self.config.output_path}")
        return self.config.output_path
```

- Loads the trace rows.
- Ensures the output directory exists.
- Writes the complete HTML report to disk.
- Prints the number of rows and destination path for the user.

---

## 9) Entry point

```python
if __name__ == "__main__":
    EvalReport(ReportConfig.from_args()).run()
```

- Runs the report generator as a standalone script.
- It reads the evaluation results file and writes the HTML dashboard.

---

## 10) Why this script matters

This script is what makes the evaluation results human-readable.

Without it, the pipeline would produce raw JSON traces and summary numbers, but not a shareable summary UI. The generated dashboard makes it easy to inspect:

- trace-level agreement
- probability routing decisions
- retrieval hit/rank quality
- judge disagreement patterns

It turns the evaluation output into a practical review artifact for model debugging and reporting.
