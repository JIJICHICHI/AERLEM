"""Strict TSV/NPZ data loading with row-alignment checks."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

LABEL_TO_ID = {"HH": 0, "HA": 1, "AH": 2, "AA": 3}
GROUPS = ("rst", "content_linguistic", "lexical", "rhythm_pos", "regularity")


class AERLEMDataset(Dataset):
    def __init__(self, text_file: str | Path, feature_file: str | Path) -> None:
        with Path(text_file).open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle, delimiter="\t"))
        if not rows or not {"id", "text", "label"}.issubset(rows[0]):
            raise ValueError("TSV needs id, text, and label columns")
        ids = [row["id"] for row in rows]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate sample IDs are not allowed")
        unknown = sorted({row["label"] for row in rows} - set(LABEL_TO_ID))
        if unknown:
            raise ValueError(f"Unknown labels: {unknown}")
        archive = np.load(feature_file, allow_pickle=False)
        missing = [name for name in ("ids", *GROUPS) if name not in archive]
        if missing:
            raise ValueError(f"Feature archive is missing {missing}")
        feature_ids = archive["ids"].astype(str).tolist()
        if ids != feature_ids:
            raise ValueError("TSV and NPZ IDs/order do not match")
        self.rows = rows
        self.features = {name: torch.from_numpy(archive[name].astype(np.float32)) for name in GROUPS}
        n = len(rows)
        for name, values in self.features.items():
            if values.ndim != 2 or values.shape[0] != n:
                raise ValueError(f"Invalid {name} shape: {tuple(values.shape)}")
        avail = archive["availability"] if "availability" in archive else np.ones((n, 5), bool)
        if avail.shape != (n, 5):
            raise ValueError("availability must have shape [N, 5]")
        self.availability = torch.from_numpy(avail.astype(bool))

    @property
    def evidence_dims(self) -> dict[str, int]:
        return {name: values.shape[1] for name, values in self.features.items()}

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        return {"id": row["id"], "text": row["text"], "label": LABEL_TO_ID[row["label"]],
                "evidence": {name: values[index] for name, values in self.features.items()},
                "availability": self.availability[index]}


def make_collator(tokenizer, max_length: int):
    def collate(items):
        encoded = tokenizer([item["text"] for item in items], padding=True, truncation=True,
                            max_length=max_length, return_tensors="pt")
        encoded.update({
            "ids": [item["id"] for item in items],
            "labels": torch.tensor([item["label"] for item in items]),
            "evidence_features": {name: torch.stack([item["evidence"][name] for item in items])
                                  for name in GROUPS},
            "evidence_availability": torch.stack([item["availability"] for item in items]),
        })
        return encoded
    return collate
