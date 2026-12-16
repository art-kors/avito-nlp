"""Dialogue-level BERT selection of exact buyer-price spans.

Data preparation needs only the standard library. Torch/Transformers are
imported lazily, so coverage and baseline analysis work without model weights.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from .price_filter import (
    NONE, candidate_value, extract_candidates, parse_payload, predict_row,
    score_candidate,
)

VERTICALS = ("Goods", "Transport", "Realty", "Services")
MARKERS = ["[BUYER]", "[SELLER]", "[PRICE]", "[/PRICE]"]
REASONS = (
    "offer_word", "preposition", "offer_after", "budget_before", "short",
    "price_only", "prev_asks_price", "prev_has_number", "non_price_question",
    "cash_bargain", "unit", "unit_before", "time", "date", "date_like",
    "arithmetic", "bad_context", "comparison", "past_or_other", "rejection",
    "strong_rejection", "confirmation", "bare", "year_like", "preposition_bonus",
)
FEATURE_NAMES = (
    "log_value", "missing_value", "length", "relative_message", "relative_start",
    "log_candidate_count", "value_rank", "rule_score", "has_scale", "has_currency",
    "left_negation", "right_negation", "left_offer", "right_offer",
    "left_delivery", "right_delivery", "word_price",
) + tuple(f"rule_{r}" for r in REASONS) + tuple(f"vertical_{v}" for v in VERTICALS)


@dataclass
class Config:
    checkpoint: str = "DeepPavlov/rubert-base-cased"
    seed: int = 42
    dev_fraction: float = 0.15
    max_length: int = 256
    neighbor_messages: int = 2
    batch_size: int = 1  # dialogues, not candidate contexts
    grad_accumulation: int = 8
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    epochs: int = 3
    warmup_fraction: float = 0.1
    use_features: bool = False
    encoder_chunk_size: int = 8
    gradient_checkpointing: bool = True
    max_grad_norm: float = 1.0
    output_dir: str = "artifacts/bert_text"


@dataclass
class PriceOption:
    text: str
    start: int
    end: int
    message_index: int
    value: float | None
    features: list[float]


@dataclass
class Dialogue:
    chat_id: str
    vertical: str
    messages: list[dict[str, Any]]
    options: list[PriceOption]
    target: str | None

    @property
    def gold_indices(self) -> list[int]:
        if self.target is None:
            return []
        if self.target == NONE:
            return [len(self.options)]
        return [i for i, c in enumerate(self.options) if c.text == self.target]


def load_rows(path: str | Path, labeled: bool = True) -> list[dict[str, str]]:
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        required = {"chat_id", "vertical", "payload"} | ({"target"} if labeled else set())
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"{path}: missing columns {required - set(reader.fieldnames or [])}")
        rows = list(reader)
    for i, row in enumerate(rows):
        if not row["chat_id"] or row["vertical"] not in VERTICALS:
            raise ValueError(f"{path}:{i + 2}: invalid id/vertical")
        if labeled and not row["target"]:
            raise ValueError(f"{path}:{i + 2}: empty target")
        messages = parse_payload(row["payload"])
        if not isinstance(messages, list) or any(
            not isinstance(m, dict) or type(m.get("side")) is not bool
            or not isinstance(m.get("text"), str) for m in messages
        ):
            raise ValueError(f"{path}:{i + 2}: invalid messages")
    return rows


def payload_key(row: dict[str, str]) -> str:
    canonical = json.dumps(parse_payload(row["payload"]), ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def audit(rows: list[dict[str, str]]) -> dict[str, Any]:
    ids = Counter(r["chat_id"] for r in rows)
    payloads = Counter(payload_key(r) for r in rows)
    labels: dict[str, set[str]] = defaultdict(set)
    missing, seller_only = [], []
    for row in rows:
        target = row.get("target")
        if target is None:
            continue
        labels[payload_key(row)].add(target)
        if target != NONE:
            msgs = parse_payload(row["payload"])
            if not any(target in m["text"] for m in msgs if m["side"] is False):
                missing.append(row["chat_id"])
                if any(target in m["text"] for m in msgs if m["side"] is True):
                    seller_only.append(row["chat_id"])
    return {
        "rows": len(rows),
        "verticals": dict(Counter(r["vertical"] for r in rows)),
        "positives": dict(Counter(r["vertical"] for r in rows if r.get("target", NONE) != NONE)),
        "duplicate_id_extra_rows": sum(n - 1 for n in ids.values()),
        "duplicate_payload_extra_rows": sum(n - 1 for n in payloads.values()),
        "conflicting_payloads": [k for k, values in labels.items() if len(values) > 1],
        "target_not_in_buyer": missing,
        "target_only_in_seller": seller_only,
    }


def grouped_split(
    rows: list[dict[str, str]], fraction: float = 0.15, seed: int = 42,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Connected components of shared ID OR payload cannot cross the split."""
    if not 0 < fraction < 1:
        raise ValueError("fraction must be between 0 and 1")
    parent = list(range(len(rows)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    seen: dict[tuple[str, str], int] = {}
    for i, row in enumerate(rows):
        for key in (("id", row["chat_id"]), ("payload", payload_key(row))):
            if key in seen:
                parent[root(i)] = root(seen[key])
            seen[key] = i
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(rows)):
        groups[root(i)].append(i)
    strata: dict[tuple, list[list[int]]] = defaultdict(list)
    for indices in groups.values():
        # Mixed-label components remain together; use their majority stratum.
        label = Counter((rows[i]["vertical"], rows[i]["target"] != NONE) for i in indices)
        strata[label.most_common(1)[0][0]].append(indices)
    rng = random.Random(seed)
    dev_indices = set()
    for components in strata.values():
        rng.shuffle(components)
        count = round(len(components) * fraction)
        if len(components) > 1:
            count = max(1, min(len(components) - 1, count))
        for group in components[:count]:
            dev_indices.update(group)
    return (
        [r for i, r in enumerate(rows) if i not in dev_indices],
        [r for i, r in enumerate(rows) if i in dev_indices],
    )


def _features(c, text: str, messages: list, vertical: str, values: list) -> list[float]:
    left, right = text[max(0, c.start - 60):c.start], text[c.end:c.end + 60]
    neg = r"(?i)\b(?:не|дорого|дороговато|перебор)\b"
    offer = r"(?i)(?:забер|купл|готов|бюджет|максимум|рассчитыва|предлаг|дам)"
    delivery = r"(?i)(?:достав|пересыл|почт|скид|доплат|обмен)"
    valid = sorted(set(v for v in values if v is not None))
    rank = valid.index(c.value) / max(1, len(valid) - 1) if c.value in valid else 0.0
    return [
        math.log1p(max(c.value or 0, 0)), float(c.value is None),
        len(c.text) / 40, c.message_index / max(1, len(messages) - 1),
        c.start / max(1, len(text)), math.log1p(len(values)), rank, c.score,
        float(bool(re.search(r"(?i)(?:тыс|тыщ|млн|мил|лям|\d\s*[тк]\b)", c.text))),
        float(bool(re.search(r"(?i)(?:руб|₽|\$|€|\bр\b)", c.text))),
        float(bool(re.search(neg, left))), float(bool(re.search(neg, right))),
        float(bool(re.search(offer, left))), float(bool(re.search(offer, right))),
        float(bool(re.search(delivery, left))), float(bool(re.search(delivery, right))),
        float(not any(ch.isdigit() for ch in c.text)),
        *[float(reason in c.reasons) for reason in REASONS],
        *[float(vertical == v) for v in VERTICALS],
    ]


def prepare_dialogue(row: dict[str, str]) -> Dialogue:
    messages = parse_payload(row["payload"])
    candidates = []
    for idx, msg in enumerate(messages):
        if msg["side"] is not False:
            continue
        for raw in extract_candidates(msg["text"]):
            # Enforce the exact substring contract even after placeholder masking.
            if msg["text"][raw.start:raw.end] != raw.text:
                continue
            c = replace(raw, message_index=idx, value=candidate_value(raw.text))
            candidates.append(score_candidate(msg["text"], c, idx, messages))
    values = [c.value for c in candidates]
    options = [
        PriceOption(c.text, c.start, c.end, c.message_index, c.value,
                    _features(c, messages[c.message_index]["text"], messages, row["vertical"], values))
        for c in candidates
    ]
    return Dialogue(row["chat_id"], row["vertical"], messages, options, row.get("target"))


def coverage(dialogues: list[Dialogue]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for vertical in (*VERTICALS, "ALL"):
        subset = [d for d in dialogues if vertical == "ALL" or d.vertical == vertical]
        positive = [d for d in subset if d.target not in (NONE, None)]
        covered = sum(bool(d.gold_indices) for d in positive)
        result[vertical] = {
            "positive": len(positive), "covered": covered,
            "recall": covered / len(positive) if positive else 0.0,
            "missing_ids": [d.chat_id for d in positive if not d.gold_indices],
            "max_candidates": max((len(d.options) for d in subset), default=0),
        }
    return result


def evaluate(dialogues: list[Dialogue], predictions: list[str]) -> dict[str, Any]:
    if len(dialogues) != len(predictions):
        raise ValueError("Prediction count mismatch")
    stats = {v: Counter() for v in VERTICALS}
    for d, pred in zip(dialogues, predictions):
        if d.target is None:
            raise ValueError("Evaluation requires labels")
        if not pred:
            raise ValueError("Empty prediction")
        s = stats[d.vertical]
        s["n"] += 1
        s["P"] += pred != NONE
        s["T"] += d.target != NONE
        s["C"] += pred == d.target and pred != NONE
        if pred != d.target:
            s["FP" if d.target == NONE else "FN" if pred == NONE else "WRONG"] += 1
    report = {}
    for vertical, s in stats.items():
        p, t, c = s["P"], s["T"], s["C"]
        report[vertical] = {**dict(s), "f1": 2 * c / (p + t) if p + t else 0.0,
                            "precision": c / p if p else 0.0,
                            "recall": c / t if t else 0.0}
    return {"macro_f1": sum(s["f1"] for s in report.values()) / 4, "verticals": report}


def baseline(rows: list[dict[str, str]]) -> list[str]:
    return [predict_row(row) for row in rows]


class FeatureScaler:
    def fit(self, dialogues: list[Dialogue]) -> "FeatureScaler":
        features = [c.features for d in dialogues for c in d.options]
        n = len(features)
        if not n:
            raise ValueError("No training candidates")
        self.mean = [sum(x[i] for x in features) / n for i in range(len(FEATURE_NAMES))]
        self.std = [
            max((sum((x[i] - self.mean[i]) ** 2 for x in features) / n) ** 0.5, 1e-6)
            for i in range(len(FEATURE_NAMES))
        ]
        return self

    def transform(self, features: list[float]) -> list[float]:
        return [max(-10.0, min(10.0, (x - m) / s))
                for x, m, s in zip(features, self.mean, self.std)]

    def to_dict(self) -> dict:
        return {"names": list(FEATURE_NAMES), "mean": self.mean, "std": self.std}

    @classmethod
    def from_dict(cls, data: dict) -> "FeatureScaler":
        if data["names"] != list(FEATURE_NAMES):
            raise ValueError("Feature schema mismatch")
        obj = cls()
        obj.mean, obj.std = data["mean"], data["std"]
        return obj


def role_message(message: dict) -> str:
    role = "[SELLER]" if message["side"] else "[BUYER]"
    # Input text is untrusted: literal markers must not impersonate boundaries.
    text = message["text"]
    for marker in MARKERS:
        text = text.replace(marker, marker.lower())
    return f"{role} {text}"


def candidate_context(d: Dialogue, c: PriceOption, neighbors: int) -> tuple[str, str, str]:
    i = c.message_index
    before = "\n".join(role_message(m) for m in d.messages[max(0, i - neighbors):i])
    after = "\n".join(role_message(m) for m in d.messages[i + 1:i + 1 + neighbors])
    # Escape marker-like text without changing the stored original substring.
    msg = role_message(d.messages[i])[len("[BUYER] "):]
    return before + "\n[BUYER] " + msg[:c.start], c.text, msg[c.end:] + "\n" + after


def encode_input(tokenizer, ids: list[int]) -> dict:
    if hasattr(tokenizer, "prepare_for_model"):
        return tokenizer.prepare_for_model(ids, return_attention_mask=True)
    # The Rust backend in Transformers 5 cannot post-process a list of IDs.
    return {"input_ids": [tokenizer.cls_token_id, *ids, tokenizer.sep_token_id]}


def encode_candidate(tokenizer, d: Dialogue, c: PriceOption, config: Config) -> dict:
    """Crop tokens around the price, always retaining both boundary markers."""
    left, price, right = candidate_context(d, c, config.neighbor_messages)
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    prefix = encode(f"Категория: {d.vertical}. ")
    center = [tokenizer.convert_tokens_to_ids("[PRICE]")] + encode(price) + [
        tokenizer.convert_tokens_to_ids("[/PRICE]")]
    budget = config.max_length - tokenizer.num_special_tokens_to_add(pair=False) - len(prefix) - len(center)
    if budget < 0:
        raise ValueError(f"Price span does not fit max_length: {c.text!r}")
    left_ids, right_ids = encode(left), encode(right)
    nleft = min(len(left_ids), int(budget * 0.6))
    nright = min(len(right_ids), budget - nleft)
    nleft = min(len(left_ids), budget - nright)
    ids = prefix + (left_ids[-nleft:] if nleft else []) + center + right_ids[:nright]
    return encode_input(tokenizer, ids)


class DialogueCollator:
    def __init__(self, tokenizer, scaler: FeatureScaler, config: Config):
        self.tokenizer, self.scaler, self.config = tokenizer, scaler, config

    def __call__(self, dialogues: list[Dialogue]) -> dict:
        import torch
        encoded, features, counts = [], [], []
        for d in dialogues:
            counts.append(len(d.options))
            for c in d.options:
                encoded.append(encode_candidate(self.tokenizer, d, c, self.config))
                features.append(self.scaler.transform(c.features))
            # A separate dialogue-conditioned representation for NONE.
            # Head + tail: avoid considering only the first messages.
            text = "\n".join(role_message(m) for m in d.messages)
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            prefix = self.tokenizer.encode(f"Категория: {d.vertical}. ", add_special_tokens=False)
            budget = self.config.max_length - self.tokenizer.num_special_tokens_to_add(False) - len(prefix)
            if budget < 0:
                raise ValueError("max_length too small")
            if len(tokens) > budget:
                head = budget // 2
                tokens = tokens[:head] + (tokens[-(budget - head):] if budget - head else [])
            encoded.append(encode_input(self.tokenizer, prefix + tokens))
            features.append([0.0] * len(FEATURE_NAMES))
        batch = self.tokenizer.pad(encoded, padding=True, return_tensors="pt")
        return {
            "tokens": batch, "features": torch.tensor(features, dtype=torch.float32),
            "counts": counts, "gold": [d.gold_indices for d in dialogues],
        }


def seed_everything(seed: int) -> None:
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_tokenizer(checkpoint: str):
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})
    return tokenizer


def build_model(config: Config, tokenizer, pretrained: bool = True, encoder_config_path=None):
    import torch
    from torch import nn
    from transformers import AutoConfig, AutoModel

    class PriceSelector(nn.Module):
        def __init__(self):
            super().__init__()
            if pretrained:
                self.encoder = AutoModel.from_pretrained(config.checkpoint)
            else:
                encoder_config = AutoConfig.from_pretrained(encoder_config_path or config.checkpoint)
                self.encoder = AutoModel.from_config(encoder_config)
            self.encoder.resize_token_embeddings(len(tokenizer))
            if config.gradient_checkpointing:
                self.encoder.gradient_checkpointing_enable()
            hidden = self.encoder.config.hidden_size
            size = hidden * 2 + (len(FEATURE_NAMES) if config.use_features else 0)
            self.candidate_head = nn.Sequential(nn.Linear(size, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
            self.none_head = nn.Sequential(nn.Linear(hidden, 128), nn.GELU(), nn.Dropout(0.1), nn.Linear(128, 1))
            self.open_id = tokenizer.convert_tokens_to_ids("[PRICE]")
            self.close_id = tokenizer.convert_tokens_to_ids("[/PRICE]")

        def forward(self, tokens, features, counts, gold=None):
            # Chunk the encoder for smaller temporary tensors. Checkpointing
            # reduces saved activations; all candidate logits remain joint.
            chunks = []
            chunk_size = config.encoder_chunk_size
            for start in range(0, tokens["input_ids"].shape[0], chunk_size):
                part = {k: v[start:start + chunk_size] for k, v in tokens.items()}
                hidden = self.encoder(**part).last_hidden_state
                ids = part["input_ids"]
                positions = torch.arange(ids.shape[1], device=ids.device)[None, :]
                opening = (ids == self.open_id).int().argmax(dim=1)
                closing = (ids == self.close_id).int().argmax(dim=1)
                mask = (positions > opening[:, None]) & (positions < closing[:, None])
                pooled = (hidden * mask[:, :, None]).sum(1) / mask.sum(1).clamp_min(1)[:, None]
                chunks.append((hidden[:, 0], pooled))
            cls = torch.cat([x[0] for x in chunks])
            span = torch.cat([x[1] for x in chunks])
            pieces = [cls, span] + ([features] if config.use_features else [])
            all_candidate_scores = self.candidate_head(torch.cat(pieces, dim=1)).squeeze(-1)
            all_none_scores = self.none_head(cls).squeeze(-1)
            logits, losses, offset = [], [], 0
            for i, count in enumerate(counts):
                scores = torch.cat((
                    all_candidate_scores[offset:offset + count],
                    all_none_scores[offset + count:offset + count + 1],
                ))
                logits.append(scores)
                if gold is not None:
                    if not gold[i]:
                        raise ValueError("Uncovered positive cannot be trained as NONE")
                    # Marginal likelihood over all positions with the right text.
                    losses.append(torch.logsumexp(scores, 0) - torch.logsumexp(scores[gold[i]], 0))
                offset += count + 1
            return {"logits": logits, "loss": torch.stack(losses).mean() if losses else None}

    return PriceSelector()


def _device_batch(batch: dict, device) -> dict:
    return {**batch, "tokens": {k: v.to(device) for k, v in batch["tokens"].items()},
            "features": batch["features"].to(device)}


def predict(model, dialogues: list[Dialogue], collator: DialogueCollator, device,
            batch_size: int = 1) -> tuple[list[str], list[list[float]]]:
    import torch
    from torch.utils.data import DataLoader
    model.eval()
    predictions = [NONE] * len(dialogues)
    probabilities = [[1.0] if not d.options else [] for d in dialogues]
    active = [i for i, d in enumerate(dialogues) if d.options]
    offset = 0
    with torch.no_grad():
        for batch in DataLoader([dialogues[i] for i in active], batch_size=batch_size, collate_fn=collator):
            batch = _device_batch(batch, device)
            out = model(batch["tokens"], batch["features"], batch["counts"])
            for logits in out["logits"]:
                index = active[offset]
                d = dialogues[index]
                probs = logits.float().softmax(0).cpu().tolist()
                best = max(range(len(probs)), key=probs.__getitem__)
                predictions[index] = d.options[best].text if best < len(d.options) else NONE
                probabilities[index] = probs
                offset += 1
    return predictions, probabilities


def save_json(path: str | Path, value: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def train(train_dialogues: list[Dialogue], dev_dialogues: list[Dialogue],
          config: Config, tokenizer=None) -> dict:
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup
    if not train_dialogues or not dev_dialogues:
        raise ValueError("Both train and dev must be non-empty")
    if any(d.target is None for d in train_dialogues + dev_dialogues):
        raise ValueError("Train/dev must have labels")
    if min(config.batch_size, config.grad_accumulation, config.epochs, config.encoder_chunk_size) < 1:
        raise ValueError("Batch sizes, accumulation and epochs must be positive")
    output = Path(config.output_dir)
    if (output / "best.pt").exists():
        raise FileExistsError(f"{output}/best.pt exists; choose a new run directory")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    tokenizer = tokenizer or load_tokenizer(config.checkpoint)
    # No-candidate NONE dialogues have exactly one possible answer and zero
    # gradient. Keep them in evaluation, but don't spend encoder time on them.
    eligible = [d for d in train_dialogues if d.gold_indices and d.options]
    if not eligible:
        raise ValueError("No trainable dialogues")
    scaler = FeatureScaler().fit(eligible)
    collator = DialogueCollator(tokenizer, scaler, config)
    loader = DataLoader(eligible, batch_size=config.batch_size, shuffle=True,
                        collate_fn=collator, generator=torch.Generator().manual_seed(config.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, tokenizer).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    steps = math.ceil(len(loader) / config.grad_accumulation) * config.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * config.warmup_fraction), steps)
    amp = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    tokenizer.save_pretrained(output / "tokenizer")
    model.encoder.config.save_pretrained(output / "encoder_config")
    save_json(output / "config.json", asdict(config))
    save_json(output / "feature_scaler.json", scaler.to_dict())
    save_json(output / "data_manifest.json", {
        name: [
            {"chat_id": d.chat_id, "vertical": d.vertical, "target": d.target,
             "payload_hash": hashlib.sha256(
                 json.dumps(d.messages, sort_keys=True, ensure_ascii=False).encode()
             ).hexdigest()}
            for d in data
        ] for name, data in (("train", train_dialogues), ("dev", dev_dialogues))
    })
    history, best = [], -1.0
    import platform
    import transformers
    save_json(output / "environment.json", {
        "python": platform.python_version(), "torch": torch.__version__,
        "transformers": transformers.__version__, "device": str(device),
        "source_checkpoint_revision": getattr(model.encoder.config, "_commit_hash", None),
        "eligible_train": len(eligible),
        "excluded_uncovered_train": sum(not d.gold_indices for d in train_dialogues),
        "skipped_forced_none_train": sum(d.target == NONE and not d.options for d in train_dialogues),
    })
    for epoch in range(config.epochs):
        epoch_started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        for step, batch in enumerate(loader):
            batch = _device_batch(batch, device)
            # Correct denominator for the final incomplete accumulation window.
            window_start = (step // config.grad_accumulation) * config.grad_accumulation
            window_size = min(config.grad_accumulation, len(loader) - window_start)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = model(batch["tokens"], batch["features"], batch["counts"], batch["gold"])["loss"]
            total_loss += loss.item()
            amp.scale(loss / window_size).backward()
            if (step + 1) % config.grad_accumulation == 0 or step + 1 == len(loader):
                amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)
                old_scale = amp.get_scale()
                amp.step(optimizer)
                amp.update()
                if amp.get_scale() >= old_scale:
                    scheduler.step()
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 100 == 0:
                print(f"epoch={epoch + 1} batch={step + 1}/{len(loader)} "
                      f"loss={total_loss / (step + 1):.4f}", flush=True)
        preds, _ = predict(model, dev_dialogues, collator, device, config.batch_size)
        metrics = evaluate(dev_dialogues, preds)  # includes uncovered positives
        record = {"epoch": epoch + 1, "loss": total_loss / len(loader),
                  "seconds": time.monotonic() - epoch_started, **metrics}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_json(output / "history.json", history)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save(model.state_dict(), output / "best.pt")
    # Return the best, not the final epoch.
    model.load_state_dict(torch.load(output / "best.pt", map_location=device, weights_only=True))
    return {"model": model, "tokenizer": tokenizer, "scaler": scaler, "collator": collator,
            "device": device, "history": history, "best_macro_f1": best}


def load_run(directory: str | Path) -> dict:
    import torch
    from transformers import AutoTokenizer
    directory = Path(directory)
    config = Config(**json.loads((directory / "config.json").read_text()))
    tokenizer = AutoTokenizer.from_pretrained(directory / "tokenizer")
    scaler = FeatureScaler.from_dict(json.loads((directory / "feature_scaler.json").read_text()))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(config, tokenizer, pretrained=False,
                        encoder_config_path=directory / "encoder_config").to(device)
    model.load_state_dict(torch.load(directory / "best.pt", map_location=device, weights_only=True))
    return {"model": model, "tokenizer": tokenizer, "scaler": scaler,
            "collator": DialogueCollator(tokenizer, scaler, config), "device": device}


def error_rows(dialogues: list[Dialogue], predictions: list[str],
               probabilities: list[list[float]], baseline_predictions: list[str] | None = None) -> list[dict]:
    if not (len(dialogues) == len(predictions) == len(probabilities)):
        raise ValueError("Length mismatch")
    result = []
    for i, (d, pred, probs) in enumerate(zip(dialogues, predictions, probabilities)):
        if pred == d.target:
            continue
        labels = [c.text for c in d.options] + [NONE]
        if len(labels) != len(probs):
            raise ValueError("Candidate probability count mismatch")
        top = sorted(range(len(probs)), key=probs.__getitem__, reverse=True)[:5]
        result.append({
            "chat_id": d.chat_id, "vertical": d.vertical, "gold": d.target, "pred": pred,
            "kind": "FP" if d.target == NONE else "FN" if pred == NONE else "WRONG",
            "gold_covered": bool(d.gold_indices),
            "baseline": baseline_predictions[i] if baseline_predictions is not None else None,
            "top_candidates": [{"text": labels[j], "probability": probs[j]} for j in top],
            "messages": d.messages,
        })
    return result


def bootstrap_delta(dialogues: list[Dialogue], a: list[str], b: list[str],
                    repeats: int = 1000, seed: int = 42) -> dict:
    """Paired bootstrap of B-A, stratified by vertical, clustered by payload."""
    if len(dialogues) != len(a) or len(a) != len(b) or repeats < 1:
        raise ValueError("Invalid bootstrap input")
    groups: dict[str, dict[str, list[int]]] = {v: defaultdict(list) for v in VERTICALS}
    for i, d in enumerate(dialogues):
        key = json.dumps(d.messages, sort_keys=True, ensure_ascii=False)
        groups[d.vertical][key].append(i)
    if any(not g for g in groups.values()):
        raise ValueError("Bootstrap needs all four verticals")
    rng, deltas = random.Random(seed), []
    for _ in range(repeats):
        indices = []
        for vertical in VERTICALS:
            components = list(groups[vertical].values())
            for _ in components:
                indices.extend(rng.choice(components))
        sample = [dialogues[i] for i in indices]
        deltas.append(evaluate(sample, [b[i] for i in indices])["macro_f1"]
                      - evaluate(sample, [a[i] for i in indices])["macro_f1"])
    deltas.sort()
    return {"delta": evaluate(dialogues, b)["macro_f1"] - evaluate(dialogues, a)["macro_f1"],
            "ci95": [deltas[int((repeats - 1) * q)] for q in (0.025, 0.975)],
            "repeats": repeats}


def write_submission(path: str | Path, dialogues: list[Dialogue], predictions: list[str]) -> None:
    if len(dialogues) != len(predictions):
        raise ValueError("Prediction count mismatch")
    ids = [d.chat_id for d in dialogues]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate chat_id")
    for d, pred in zip(dialogues, predictions):
        if not pred or (pred != NONE and not any(pred == c.text for c in d.options)):
            raise ValueError(f"Not an exact buyer candidate: {d.chat_id} {pred!r}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Never silently replace an existing submission.
    with path.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["chat_id", "target_price"])
        writer.writerows(zip(ids, predictions))
