"""Load the official data files. The development set is split off the training file;
the official test file is read only by the test evaluation."""

import hashlib
import json
import random
from pathlib import Path

from .tasks import row_fields, system_prompt

ROOT = Path(__file__).resolve().parents[1]


def load_rows(path, expected_count, task):
    rows = []
    with Path(path).open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            question, answer = row_fields(json.loads(line), task)
            if not isinstance(question, str) or not question.strip():
                raise ValueError(f"Missing question at row {index}")
            prompt = [{"role": "system", "content": system_prompt(task)}, {"role": "user", "content": question}]
            rows.append({"example_id": index, "question": question, "task": task, "answer": answer, "prompt": prompt})
    if expected_count is not None and len(rows) != expected_count:
        raise ValueError(f"Expected {expected_count} rows, found {len(rows)} in {path}")
    return rows


def split_training(rows, validation_size=500, seed=42):
    if not 0 < validation_size < len(rows):
        raise ValueError("validation_size must be between 1 and training size - 1")
    indices = list(range(len(rows)))
    random.Random(seed).shuffle(indices)
    validation_ids = set(indices[:validation_size])
    train = [row for row in rows if row["example_id"] not in validation_ids]
    validation = [row for row in rows if row["example_id"] in validation_ids]
    return train, validation


def split_manifest(path, train, validation, seed):
    return {"source": str(Path(path).resolve()), "source_sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "seed": seed, "train_ids": [x["example_id"] for x in train],
            "validation_ids": [x["example_id"] for x in validation]}


def limit_rows(rows, limit, seed):
    if limit >= len(rows):
        return rows
    if limit <= 0:
        raise ValueError("Row limits must be positive")
    return sorted(random.Random(seed).sample(rows, limit), key=lambda row: row["example_id"])
