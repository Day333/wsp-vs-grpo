"""Download the four benchmarks from the Hugging Face Hub and write them as JSON lines under datasets/.

The files are taken at the repository revisions used in the paper and written one record per line, with the
fields in their source order:

    datasets/gsm8k/{train,test}.jsonl
    datasets/MATH/{train,test}.jsonl              (the seven subjects in alphabetical order)
    datasets/boolq/{train,validation}.jsonl       (the validation split is the held-out set)
    datasets/ARC-Challenge/{train,validation,test}.jsonl

usage: python scripts/download_datasets.py [--root datasets]
"""
import argparse
import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

MATH_SUBJECTS = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra", "number_theory",
                 "prealgebra", "precalculus")
SOURCES = {
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866",
              {split: [f"main/{split}-00000-of-00001.parquet"] for split in ("train", "test")}),
    "MATH": ("EleutherAI/hendrycks_math", "21a5633873b6a120296cce3e2df9d5550074f4a3",
             {split: [f"{subject}/{split}-00000-of-00001.parquet" for subject in MATH_SUBJECTS]
              for split in ("train", "test")}),
    "boolq": ("google/boolq", "35b264d03638db9f4ce671b711558bf7ff0f80d5",
              {split: [f"data/{split}-00000-of-00001.parquet"] for split in ("train", "validation")}),
    "ARC-Challenge": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453",
                      {split: [f"ARC-Challenge/{split}-00000-of-00001.parquet"]
                       for split in ("train", "validation", "test")}),
}
ROWS = {("gsm8k", "train"): 7473, ("gsm8k", "test"): 1319, ("MATH", "train"): 7500, ("MATH", "test"): 5000,
        ("boolq", "train"): 9427, ("boolq", "validation"): 3270, ("ARC-Challenge", "train"): 1119,
        ("ARC-Challenge", "validation"): 299, ("ARC-Challenge", "test"): 1172}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="datasets", help="output directory (default: datasets)")
    args = parser.parse_args()
    for name, (repo, revision, splits) in SOURCES.items():
        out_dir = Path(args.root) / name
        out_dir.mkdir(parents=True, exist_ok=True)
        for split, files in splits.items():
            records = []
            for file in files:
                path = hf_hub_download(repo, file, repo_type="dataset", revision=revision)
                records += pq.read_table(path).to_pylist()
            if len(records) != ROWS[(name, split)]:
                raise SystemExit(f"{name}/{split}: expected {ROWS[(name, split)]} rows, got {len(records)}")
            target = out_dir / f"{split}.jsonl"
            with open(target, "w", encoding="utf-8", newline="\n") as handle:
                for record in records:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            digest = hashlib.sha256(target.read_bytes()).hexdigest()
            print(f"{target}: {len(records)} rows, sha256 {digest}")


if __name__ == "__main__":
    main()
