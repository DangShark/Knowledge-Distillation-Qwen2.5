"""Evaluate any checkpoint on GSM8K with one fixed protocol.

Use the same command for the off-the-shelf Instruct model and for every trained student,
so the numbers are comparable. Per-question predictions are saved; kd.compare uses them
for paired significance tests.

  python -m kd.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --split test --n_shot 0 \
      --out results/instruct_test_0shot
  python -m kd.evaluate --model ckpt/sft --split test --n_shot 0 --num_samples 8 \
      --temperature 0.7 --out results/sft_test_maj8      # adds maj@8 / pass@8
"""
from __future__ import annotations

import argparse
import json
import os
from collections import Counter
from decimal import Decimal

from .common import extract_answer, load_gsm8k, render_prompt, set_seed
from .generation import Generator


def majority(preds):
    votes = Counter(p for p in preds if p is not None)
    if not votes:
        return None
    return votes.most_common(1)[0][0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--split", default="test", choices=["test", "dev"])
    ap.add_argument("--n_shot", type=int, default=0, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--num_samples", type=int, default=1, help="1 = greedy; >1 = sampling for maj@k")
    ap.add_argument("--temperature", type=float, default=0.7, help="only used when num_samples > 1")
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--limit", type=int, default=None, help="debug: first N questions only")
    ap.add_argument("--max_num_seqs", type=int, default=None,
                    help="vLLM concurrent sequences (default: vLLM's, 256 on GPUs < 70 GB)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True, help="output prefix; writes <out>.jsonl and <out>.summary.json")
    args = ap.parse_args()

    set_seed(args.seed)
    rows = load_gsm8k(args.split)
    if args.limit:
        rows = rows[: args.limit]

    gen = Generator(args.model, backend=args.backend, batch_size=args.batch_size, seed=args.seed,
                    max_num_seqs=args.max_num_seqs)
    prompts = [render_prompt(gen.tok, r["question"], args.n_shot) for r in rows]
    greedy = args.num_samples == 1
    outs = gen.generate(
        prompts,
        n=args.num_samples,
        temperature=0.0 if greedy else args.temperature,
        top_p=args.top_p,
        max_new_tokens=args.max_new_tokens,
    )

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n_correct = n_maj = n_pass = n_noans = n_unfinished = tot_tokens = n_lenient = 0
    with open(args.out + ".jsonl", "w", encoding="utf-8") as f:
        for r, samples in zip(rows, outs):
            preds = [extract_answer(s["text"]) for s in samples]
            corr = [p is not None and Decimal(p) == Decimal(r["answer"]) for p in preds]
            maj = majority(preds)
            maj_ok = maj is not None and Decimal(maj) == Decimal(r["answer"])
            preds_len = [extract_answer(s["text"], lenient=True) for s in samples]
            maj_len = majority(preds_len)
            ok_len = (maj_len if not greedy else preds_len[0])
            ok_len = ok_len is not None and Decimal(ok_len) == Decimal(r["answer"])
            n_lenient += int(ok_len)
            n_correct += int(corr[0])
            n_maj += int(maj_ok)
            n_pass += int(any(corr))
            n_noans += sum(p is None for p in preds)
            n_unfinished += sum(not s["finished"] for s in samples)
            tot_tokens += sum(s["num_tokens"] for s in samples)
            f.write(
                json.dumps(
                    {
                        "id": r["id"],
                        "gold": r["answer"],
                        "correct": bool(corr[0]) if greedy else bool(maj_ok),
                        "correct_lenient": bool(ok_len),
                        "first_sample_correct": bool(corr[0]),
                        "preds": preds,
                        "completions": [s["text"] for s in samples],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    n = len(rows)
    k = args.num_samples
    summary = {
        "model": args.model,
        "split": args.split,
        "n": n,
        "n_shot": args.n_shot,
        "num_samples": k,
        "temperature": 0.0 if greedy else args.temperature,
        "max_new_tokens": args.max_new_tokens,
        "accuracy": (n_correct if greedy else n_maj) / n,
        "accuracy_lenient": n_lenient / n,
        "no_answer_rate": n_noans / (n * k),
        "hit_max_tokens_rate": n_unfinished / (n * k),
        "avg_completion_tokens": tot_tokens / (n * k),
    }
    if not greedy:
        summary.update({f"maj@{k}": n_maj / n, f"pass@{k}": n_pass / n, "sample@1": n_correct / n})
    with open(args.out + ".summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
