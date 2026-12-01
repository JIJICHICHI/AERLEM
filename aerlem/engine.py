"""Training and evaluation routines for the standard AERLEM model."""

from __future__ import annotations

from pathlib import Path
import math
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, get_linear_schedule_with_warmup

from .data import AERLEMDataset, make_collator
from .losses import AERLEMLoss
from .metrics import compute_metrics
from .model import AERLEM
from .utils import seed_everything, write_json


def _to_device(batch, device):
    return {k: ({n: v.to(device) for n, v in x.items()} if isinstance(x, dict)
                else x.to(device) if torch.is_tensor(x) else x) for k, x in batch.items()}


@torch.no_grad()
def predict(model, loader, device):
    model.eval(); labels, probabilities, ids = [], [], []
    for batch in tqdm(loader, desc="evaluate", leave=False):
        batch = _to_device(batch, device)
        outputs = model(batch["input_ids"], batch["attention_mask"], batch["evidence_features"],
                        batch["evidence_availability"])
        labels.extend(batch["labels"].cpu().tolist())
        probabilities.extend(torch.softmax(outputs["four_way_logits"], -1).cpu().tolist())
        ids.extend(batch["ids"])
    return ids, labels, probabilities


def build(cfg, split, evidence_dims=None):
    root = Path(cfg["data_dir"])
    dataset = AERLEMDataset(root / f"{split}.tsv", root / "features" / f"{split}.npz")
    if evidence_dims is not None and dataset.evidence_dims != evidence_dims:
        raise ValueError(f"Evidence dimensions differ across splits: {dataset.evidence_dims} != {evidence_dims}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["model_name"], use_fast=True)
    loader = DataLoader(dataset, batch_size=int(cfg["batch_size"]), shuffle=split == "train",
                        num_workers=int(cfg.get("num_workers", 0)),
                        collate_fn=make_collator(tokenizer, int(cfg["max_length"])))
    return dataset, loader


def make_model(cfg, evidence_dims):
    return AERLEM(
        cfg["model_name"], evidence_dims,
        content_feature_dim=int(cfg["content_feature_dim"]),
        expression_feature_dim=int(cfg["expression_feature_dim"]),
        expert_dim=int(cfg["evidence_expert_hidden"]),
        router_hidden=int(cfg["evidence_router_hidden"]),
        joint_hidden=int(cfg["joint_hidden"]), local_hidden=int(cfg["local_residual_hidden"]),
        local_window_size=int(cfg["local_window_size"]),
        local_scale_init=float(cfg["local_residual_scale_init"]), dropout=float(cfg["dropout"]),
    )


def train(cfg):
    seed_everything(int(cfg["seed"]))
    output = Path(cfg["output_dir"]); output.mkdir(parents=True, exist_ok=True)
    train_set, train_loader = build(cfg, "train")
    _, dev_loader = build(cfg, "dev", train_set.evidence_dims)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(cfg, train_set.evidence_dims).to(device)
    criterion = AERLEMLoss(
        class_weights=cfg["four_way_class_weights"],
        pair_margin_weight=float(cfg["aa_ah_margin_loss_weight"]),
        pair_margin_value=float(cfg["aa_ah_margin"]),
        ah_margin_weight=float(cfg["ah_over_aa_margin_loss_weight"]),
        ah_margin_value=float(cfg["ah_over_aa_margin"]),
        aa_ranking_weight=float(cfg["aa_ovr_ranking_loss_weight"]),
        aa_ranking_margin=float(cfg["aa_ovr_ranking_margin"]),
        hard_negative_fraction=float(cfg["aa_ovr_hard_negative_fraction"]),
    ).to(device)
    encoder_ids = {id(p) for module in (model.content_encoder, model.expression_encoder) for p in module.parameters()}
    side_modules = (model.content_head, model.expression_head, model.gate, model.classifier)
    side_ids = {id(p) for module in side_modules for p in module.parameters()}
    groups = [
        {"params": [p for p in model.parameters() if id(p) in encoder_ids], "lr": float(cfg["encoder_learning_rate"])},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids | side_ids], "lr": float(cfg["learning_rate"])},
        {"params": [p for p in model.parameters() if id(p) in side_ids], "lr": float(cfg["side_learning_rate"])},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(cfg["weight_decay"]))
    accum = int(cfg["grad_accum"])
    total_steps = max(1, math.ceil(len(train_loader) / accum) * int(cfg["num_epochs"]))
    scheduler = get_linear_schedule_with_warmup(optimizer, int(total_steps * float(cfg["warmup_ratio"])), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=bool(cfg["fp16"]) and device.type == "cuda")
    best, bad_epochs = float("-inf"), 0
    global_step = 0
    for epoch in range(1, int(cfg["num_epochs"]) + 1):
        model.train(); optimizer.zero_grad(set_to_none=True)
        progress_bar = tqdm(train_loader, desc=f"epoch {epoch}")
        for step, batch in enumerate(progress_bar, 1):
            batch = _to_device(batch, device)
            fraction = global_step / max(total_steps - 1, 1)
            start, end = float(cfg["a6_ramp_start"]), float(cfg["a6_ramp_end"])
            residual_progress = min(1.0, max(0.0, (fraction - start) / max(end - start, 1e-9)))
            temp_end = float(cfg["a6_router_temperature_schedule_end"])
            alpha = min(1.0, fraction / max(temp_end, 1e-9))
            temperature = float(cfg["a6_router_temperature_start"]) + alpha * (
                float(cfg["a6_router_temperature_end"]) - float(cfg["a6_router_temperature_start"]))
            with torch.autocast(device_type=device.type, dtype=torch.float16,
                                enabled=bool(cfg["fp16"]) and device.type == "cuda"):
                outputs = model(batch["input_ids"], batch["attention_mask"], batch["evidence_features"],
                                batch["evidence_availability"], residual_progress=residual_progress,
                                router_temperature=temperature)
                loss, _ = criterion(outputs, batch["labels"]); loss = loss / accum
            scaler.scale(loss).backward()
            if step % accum == 0 or step == len(train_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg["max_grad_norm"]))
                scaler.step(optimizer); scaler.update(); scheduler.step(); optimizer.zero_grad(set_to_none=True)
                global_step += 1
        _, dev_labels, dev_prob = predict(model, dev_loader, device)
        metrics = compute_metrics(dev_labels, dev_prob); metrics["epoch"] = epoch
        write_json(output / f"dev_epoch_{epoch}.json", metrics)
        score = metrics["selection_metric"]
        if score > best + float(cfg["early_stopping_min_delta"]):
            best, bad_epochs = score, 0
            torch.save({"model": model.state_dict(), "config": cfg, "evidence_dims": train_set.evidence_dims,
                        "epoch": epoch, "selection_metric": score}, output / "best.pt")
        elif epoch >= int(cfg["early_stopping_start_epoch"]):
            bad_epochs += 1
            if bad_epochs >= int(cfg["early_stopping_patience"]): break
    return output / "best.pt"


def evaluate(cfg, checkpoint, split="test"):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
    _, loader = build(cfg, split, saved["evidence_dims"])
    model = make_model(cfg, saved["evidence_dims"]).to(device)
    model.load_state_dict(saved["model"])
    ids, labels, probabilities = predict(model, loader, device)
    metrics = compute_metrics(labels, probabilities)
    destination = Path(cfg["output_dir"]); write_json(destination / f"{split}_metrics.json", metrics)
    write_json(destination / f"{split}_predictions.json", [
        {"id": sid, "label": int(label), "probabilities": prob}
        for sid, label, prob in zip(ids, labels, probabilities)
    ])
    return metrics
