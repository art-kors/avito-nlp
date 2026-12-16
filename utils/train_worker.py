"""Train bert_text in a separate process and save the best dev checkpoint."""

import hashlib, json, math, sys, time
from dataclasses import asdict
from pathlib import Path

import torch
from .bert_pipeline import (
    Config, NONE, Dialogue, DialogueCollator, FeatureScaler, _device_batch,
    build_model, evaluate, load_tokenizer, predict, prepare_dialogue, save_json, seed_everything,
)


def train(train_dialogues: list[Dialogue], dev_dialogues: list[Dialogue],
          config: Config, tokenizer=None) -> None:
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
        total_loss = torch.zeros((), device=device)
        for step, batch in enumerate(loader):
            batch = _device_batch(batch, device)
            # Correct denominator for the final incomplete accumulation window.
            window_start = (step // config.grad_accumulation) * config.grad_accumulation
            window_size = min(config.grad_accumulation, len(loader) - window_start)
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                loss = model(batch["tokens"], batch["features"], batch["counts"], batch["gold"])["loss"]
            total_loss.add_(loss.detach())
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
                      f"loss={total_loss.item() / (step + 1):.4f}", flush=True)
        preds, _ = predict(model, dev_dialogues, collator, device, config.batch_size)
        metrics = evaluate(dev_dialogues, preds)  # includes uncovered positives
        record = {"epoch": epoch + 1, "loss": total_loss.item() / len(loader),
                  "seconds": time.monotonic() - epoch_started, **metrics}
        history.append(record)
        print(json.dumps(record, ensure_ascii=False), flush=True)
        save_json(output / "history.json", history)
        if metrics["macro_f1"] > best:
            best = metrics["macro_f1"]
            torch.save(model.state_dict(), output / "best.pt")

if __name__ == '__main__':
    rows_path, config_json = sys.argv[1:]
    if torch.cuda.is_available():
        print(f'cuda:0 {torch.cuda.get_device_name()}', flush=True)
    rows = json.loads(Path(rows_path).read_text(encoding='utf-8'))
    train([prepare_dialogue(r) for r in rows['train']],
          [prepare_dialogue(r) for r in rows['dev']], Config(**json.loads(config_json)))
