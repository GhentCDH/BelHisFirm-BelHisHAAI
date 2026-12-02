"""Validate GLM-OCR checkpoints on the held-out part of a build_table_dataset.py dataset, through the pipeline's
own GLMOCREngine (same prompts and post-processing as the pipeline).

Table recognition ("Table Recognition:", held-out tables, raw HTML):
    table_ok      the answer holds a table
    exact         share of tables read exactly (every row, every cell)
    rows_ok       share with the right number of rows;  shape_ok  ... and the right number of columns in every row
    cell_f1       cells right in the right row and column: rows aligned (Needleman-Wunsch on row text similarity),
                  then cells compared column by column; F1 over the predicted and the true cells
    grid_cer      CER of the table as text, one row per line, cells joined by " | " (counts structure errors too)
    text_cer      CER of the cell text only (rows and cells joined by spaces): reading errors only
Plain transcription (TABLE_OCR_PROMPT, held-out plain-text pairs, HTML stripped as the pipeline does):
    plain_cer     CER against the corrected transcription: should not get worse than the checkpoint in use

Per-sample predictions go to <out>/<label>/, the summary of every evaluated checkpoint to <out>/summary.json.

Usage:
    uv run python -m src.utils.glm_training.evaluate --model zai-org/GLM-OCR --label base
    uv run python -m src.utils.glm_training.evaluate --model model/glm-ocr --label current
    uv run python -m src.utils.glm_training.evaluate --model runs/glm-ocr-tables/merged --label tables
    # through a running vLLM server instead (whatever checkpoint it serves):
    uv run python -m src.utils.glm_training.evaluate --server http://localhost:8100/v1 --label current-vllm
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from PIL import Image
from rapidfuzz.distance import Levenshtein
from rapidfuzz.fuzz import ratio

from src.processors.record_processor.utils.glm_ocr_engine import GLMOCREngine
from src.processors.record_processor.pipeline.tables.grid_read import (GRID_MAX_NEW_TOKENS, GRID_OCR_PROMPT, grid_rows,
                                                                      rows_to_text)
from src.utils.glm_training.finetune_glm_ocr import TEXT_PROMPT, load_pairs

DEFAULT_DATA = Path("datasets/glm_ocr_tables")
DEFAULT_OUT = Path("output/glm_table_eval")


def cer(reference: str, prediction: str) -> float:
    return Levenshtein.distance(reference, prediction) / max(1, len(reference))


def _norm(cell: str) -> str:
    return " ".join(cell.split())


def align_rows(truth: list[list[str]], pred: list[list[str]]) -> list[tuple[int, int]]:
    """ Pairs (i, j) of true row i and predicted row j, a global alignment on row text similarity. """

    n, m = len(truth), len(pred)
    t_text, p_text = [" ".join(r) for r in truth], [" ".join(r) for r in pred]
    gap = 0.5
    score = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        score[i][0] = -gap * i
    for j in range(1, m + 1):
        score[0][j] = -gap * j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            sim = ratio(t_text[i - 1], p_text[j - 1]) / 100
            score[i][j] = max(score[i - 1][j - 1] + sim - 0.5, score[i - 1][j] - gap, score[i][j - 1] - gap)
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        sim = ratio(t_text[i - 1], p_text[j - 1]) / 100
        if abs(score[i][j] - (score[i - 1][j - 1] + sim - 0.5)) < 1e-9:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif abs(score[i][j] - (score[i - 1][j] - gap)) < 1e-9:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def table_scores(truth_html: str, pred_html: str) -> dict:
    truth = [[_norm(c) for c in r] for r in grid_rows(truth_html)]
    pred = [[_norm(c) for c in r] for r in grid_rows(pred_html)]
    n_true, n_pred = sum(map(len, truth)), sum(map(len, pred))
    correct = sum(sum(a == b for a, b in zip(truth[i], pred[j])) for i, j in align_rows(truth, pred))
    return {
        "table_ok": bool(pred),
        "exact": truth == pred,
        "rows_ok": len(truth) == len(pred),
        "shape_ok": [len(r) for r in truth] == [len(r) for r in pred],
        "cell_f1": 2 * correct / max(1, n_true + n_pred),
        "grid_cer": cer(rows_to_text(truth), rows_to_text(pred)),
        "text_cer": cer(" ".join(c for r in truth for c in r if c), " ".join(c for r in pred for c in r if c)),
        "rows_true": len(truth), "rows_pred": len(pred),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="model/glm-ocr", help="Checkpoint for in-process use (default: %(default)s)")
    parser.add_argument("--server", help="Use a running GLM-OCR vLLM server instead, e.g. http://localhost:8100/v1")
    parser.add_argument("--label", required=True, help="Name of this checkpoint in the results")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA, help="(default: %(default)s)")
    parser.add_argument("--split", default="held_out", help="(default: %(default)s)")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="(default: %(default)s)")
    parser.add_argument("--skip-plain", action="store_true", help="Only the tables")
    args = parser.parse_args()

    engine = GLMOCREngine(model_id=args.model, base_url=args.server)
    out = args.out / args.label
    out.mkdir(parents=True, exist_ok=True)

    tables = load_pairs(args.data / "table" / args.split, ".html", GRID_OCR_PROMPT)
    rows, start = [], time.monotonic()
    for k, sample in enumerate(tables, 1):
        pred = engine.ocr(Image.open(sample["image"]).convert("RGB"), GRID_OCR_PROMPT, GRID_MAX_NEW_TOKENS, raw=True)
        scores = table_scores(sample["text"], pred)
        rows.append({"image": sample["image"].name, **scores, "truth": sample["text"], "prediction": pred})
        print(f"  table [{k}/{len(tables)}] {sample['image'].name[:60]}  cell_f1 {scores['cell_f1']:.3f}  "
              f"rows {scores['rows_pred']}/{scores['rows_true']}", flush=True)
    summary = {"label": args.label, "model": args.server or args.model, "tables": len(rows)}
    for key in ("table_ok", "exact", "rows_ok", "shape_ok", "cell_f1", "grid_cer", "text_cer"):
        summary[key] = round(sum(float(r[key]) for r in rows) / max(1, len(rows)), 4)
    with open(out / "tables.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    if not args.skip_plain:
        texts = load_pairs(args.data / "text" / args.split, ".txt", TEXT_PROMPT)
        refs, preds, plain = [], [], []
        for k, sample in enumerate(texts, 1):
            pred = engine.ocr(Image.open(sample["image"]).convert("RGB"), TEXT_PROMPT)
            refs.append(sample["text"])
            preds.append(pred)
            plain.append({"image": sample["image"].name, "cer": round(cer(sample["text"], pred), 4),
                          "truth": sample["text"], "prediction": pred})
            print(f"  plain [{k}/{len(texts)}] {sample['image'].name[:60]}  cer {plain[-1]['cer']:.3f}", flush=True)
        summary["plain_samples"] = len(plain)
        summary["plain_cer"] = round(sum(Levenshtein.distance(r, p) for r, p in zip(refs, preds)) / max(1, sum(map(len, refs))), 4)
        with open(out / "plain.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(plain[0]))
            writer.writeheader()
            writer.writerows(plain)
    summary["seconds"] = round(time.monotonic() - start, 1)

    summary_path = args.out / "summary.json"
    all_runs = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    all_runs[args.label] = summary
    summary_path.write_text(json.dumps(all_runs, indent=1))

    keys = ["tables", "table_ok", "exact", "rows_ok", "shape_ok", "cell_f1", "grid_cer", "text_cer", "plain_cer"]
    print("\n" + "label".ljust(16) + "".join(k.rjust(10) for k in keys))
    for label, s in all_runs.items():
        print(label.ljust(16) + "".join(str(s.get(k, "-")).rjust(10) for k in keys))
    print(f"\nPredictions in {out}/, summary in {summary_path}")


if __name__ == "__main__":
    main()
