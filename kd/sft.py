"""Stage 1: supervised fine-tuning on verified teacher solutions (black-box distillation).

  python -m kd.sft --data data/teacher7b.jsonl --out ckpt/sft

Fixes compared with the first notebook:
  * the answer ends with <|im_end|> and that token is trained, so the model stops after
    '#### n' instead of repeating it;
  * prompt and answer are tokenized separately, so the token boundary matches inference;
  * the same 0-shot prompt is used here, in distillation and in evaluation.
"""
from __future__ import annotations

import argparse
import json
import os
import random

import torch
from torch.utils.data import Dataset

from .common import encode_example, load_solution_pairs, set_seed


class PairDataset(Dataset):
    def __init__(self, pairs, tokenizer, max_len):
        self.items = []
        skipped = 0
        for p in pairs:
            enc = encode_example(tokenizer, p["question"], p["solution"], max_len)
            if enc is None:
                skipped += 1
                continue
            self.items.append(enc)
        if skipped:
            print(f"skipped {skipped} examples longer than max_len={max_len}")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, feats):
        L = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), L), self.pad_id, dtype=torch.long)
        lab = torch.full((len(feats), L), -100, dtype=torch.long)
        att = torch.zeros((len(feats), L), dtype=torch.long)
        for i, f in enumerate(feats):
            n = len(f["input_ids"])
            ids[i, :n] = torch.tensor(f["input_ids"])
            lab[i, :n] = torch.tensor(f["labels"])
            att[i, :n] = 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


def amp_flags():
    if not torch.cuda.is_available():
        return {}
    return {"bf16": True} if torch.cuda.is_bf16_supported() else {"fp16": True}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", nargs="+", required=True, help="one or more generate_data outputs")
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    # effective batch 64. Micro-batch 8: 16 x 768 tokens of 152k-vocab logits does not fit in
    # 48 GB. Trainer averages the loss over all tokens of the accumulated batch, so 8 x 8 is the
    # same update as 16 x 4.
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=8)
    ap.add_argument("--max_len", type=int, default=768)
    ap.add_argument("--warmup_ratio", type=float, default=0.03)
    ap.add_argument("--weight_decay", type=float, default=0.0)
    ap.add_argument("--max_per_question", type=int, default=None,
                    help="ablation: use at most N solutions per question (1 = old setup)")
    ap.add_argument("--max_steps", type=int, default=-1, help="debug")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--trainer_dir", default=None,
                    help="scratch dir for Trainer files (default: <out>_trainer). Put it on local "
                         "disk (e.g. /content/tmp/...) on Colab, not on Google Drive")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.model)
    pairs = load_solution_pairs(args.data)
    if args.max_per_question:
        rng = random.Random(args.seed)
        rng.shuffle(pairs)
        count, kept = {}, []
        for p in pairs:
            if count.get(p["id"], 0) < args.max_per_question:
                count[p["id"]] = count.get(p["id"], 0) + 1
                kept.append(p)
        pairs = kept
    print(f"{len(pairs)} training pairs from {len({p['id'] for p in pairs})} questions")
    ds = PairDataset(pairs, tok, args.max_len)

    # fp32 master weights; Trainer runs bf16/fp16 autocast on GPU.
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.float32)
    model.config.use_cache = False

    targs = TrainingArguments(
        output_dir=args.trainer_dir or args.out + "_trainer",
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        weight_decay=args.weight_decay,
        logging_steps=10,
        save_strategy="no",  # SFT is short; only the final model is kept
        gradient_checkpointing=args.gradient_checkpointing,
        report_to=[],
        seed=args.seed,
        dataloader_num_workers=0,
        **amp_flags(),
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=PadCollator(tok.pad_token_id))
    trainer.train()

    model.config.use_cache = True
    model.to(torch.bfloat16)  # 1 GB instead of 2 GB; evaluation runs in bf16 anyway
    model.config.dtype = "bfloat16"
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "kd_run_args.json"), "w") as f:
        json.dump(vars(args) | {"num_pairs": len(ds)}, f, indent=2)
    print("saved", args.out)


if __name__ == "__main__":
    main()
