from __future__ import annotations

import hashlib
import json
import os
import random
from dataclasses import dataclass
from pathlib import Path

from datasets import load_dataset
from dotenv import load_dotenv


@dataclass(frozen=True)
class TestsetConfig:
    dataset: str
    split: str
    size: int
    seed: int
    path: Path

    @classmethod
    def from_env(cls) -> "TestsetConfig":
        load_dotenv()
        return cls(
            dataset=os.getenv("HF_DATASET", "pavanmantha/MedQuAD_Context_GroupedQA"),
            split=os.getenv("HF_SPLIT", "train"),
            size=int(os.getenv("TESTSET_SIZE", "50")),
            seed=int(os.getenv("TESTSET_SEED", "42")),
            path=Path(os.getenv("TESTSET_PATH", "src/data/testset.jsonl")),
        )


class TestsetBuilder:
    def __init__(self, config: TestsetConfig) -> None:
        self.config = config

    @staticmethod
    def context_id(context: str) -> str:
        return hashlib.sha1(context.encode("utf-8")).hexdigest()[:16]

    def load(self):
        return load_dataset(self.config.dataset, split=self.config.split)

    def flatten(self, dataset) -> list[dict]:
        records: list[dict] = []
        for row in dataset:
            context = (row.get("context") or "").strip()
            raw_pairs = row.get("question_answer_pairs")
            if not context or not raw_pairs:
                continue
            try:
                pairs = (
                    json.loads(raw_pairs) if isinstance(raw_pairs, str) else raw_pairs
                )
            except json.JSONDecodeError:
                continue
            if not isinstance(pairs, list):
                continue
            cid = self.context_id(context)
            for pair in pairs:
                question = (pair.get("question") or "").strip()
                answer = (pair.get("answer") or "").strip()
                if question and answer:
                    records.append(
                        {
                            "context_id": cid,
                            "question": question,
                            "answer": answer,
                            "context": context,
                        }
                    )
        return records

    def sample(self, records: list[dict]) -> list[dict]:
        rng = random.Random(self.config.seed)
        shuffled = records[:]
        rng.shuffle(shuffled)
        seen: set[str] = set()
        chosen: list[dict] = []
        for rec in shuffled:
            if rec["context_id"] in seen:
                continue
            seen.add(rec["context_id"])
            chosen.append(rec)
            if len(chosen) == self.config.size:
                break
        if len(chosen) < self.config.size:
            raise RuntimeError(
                f"Only {len(chosen)} distinct contexts; cannot sample {self.config.size}."
            )
        return chosen

    def write(self, records: list[dict]) -> None:
        self.config.path.parent.mkdir(parents=True, exist_ok=True)
        with self.config.path.open("w", encoding="utf-8") as fh:
            for i, rec in enumerate(records, start=1):
                fh.write(
                    json.dumps({"id": f"q{i:03d}", **rec}, ensure_ascii=False) + "\n"
                )

    def run(self) -> None:
        dataset = self.load()
        records = self.flatten(dataset)
        chosen = self.sample(records)
        self.write(chosen)
        print(
            f"{len(dataset)} rows -> {len(records)} QA records -> {len(chosen)} written to {self.config.path} (seed={self.config.seed})"
        )


if __name__ == "__main__":
    TestsetBuilder(TestsetConfig.from_env()).run()
