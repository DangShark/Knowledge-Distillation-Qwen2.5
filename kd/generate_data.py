"""Stage 0: sample chain-of-thought solutions from a teacher and keep verified ones.

Changes from the first version of the project:
  * temperature 0.8 and 16 samples per question (was 0.2 and 6), so the samples differ;
  * keep up to 4 *distinct* correct solutions per question, picked at random (was: the
    single shortest one, which favours terse solutions that skip steps);
  * the dev split is never sampled, so it stays clean for model selection;
  * optional --fallback_gold adds the GSM8K reference solution for questions the teacher
    never solved, so the training set is not biased towards easy questions;
  * resumable: questions already in --out are skipped (Colab/Kaggle sessions die).

  python -m kd.generate_data --teacher Qwen/Qwen2.5-7B-Instruct --out data/teacher7b.jsonl
  python -m kd.generate_data --teacher Qwen/Qwen2.5-Math-7B-Instruct --out data/math7b.jsonl
"""
from __future__ import annotations

import argparse
import os
import random
import re

from .common import (
    append_jsonl,
    extract_answer,
    gold_solution_as_cot,
    is_correct,
    load_gsm8k,
    read_jsonl,
    render_prompt,
    set_seed,
    trim_after_answer,
)
from .generation import Generator


def dedupe_key(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def select_solutions(samples, gold, keep, max_tokens, rng):
    """Correct, finished, not too long, distinct; then a random subset of size <= keep."""
    good, seen = [], set()
    for s in samples:
        if not s["finished"] or s["num_tokens"] > max_tokens:
            continue
        text = trim_after_answer(s["text"])
        if extract_answer(text) is None or not is_correct(text, gold):
            continue
        key = dedupe_key(text)
        if key in seen:
            continue
        seen.add(key)
        good.append(text)
    rng.shuffle(good)
    return good[:keep]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", required=True)
    ap.add_argument("--num_samples", type=int, default=16)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--top_p", type=float, default=0.95)
    ap.add_argument("--max_new_tokens", type=int, default=512)
    ap.add_argument("--max_solution_tokens", type=int, default=450)
    ap.add_argument("--keep_per_question", type=int, default=4)
    ap.add_argument("--fallback_gold", action="store_true")
    ap.add_argument("--chunk", type=int, default=512, help="questions per write (resume granularity)")
    ap.add_argument("--backend", default="auto", choices=["auto", "vllm", "hf"])
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--load_in_4bit", action="store_true", help="only for small GPUs; sampling quality drops")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    set_seed(args.seed)
    rng = random.Random(args.seed)
    rows = load_gsm8k("train")
    if args.limit:
        rows = rows[: args.limit]
    done = {r["id"] for r in read_jsonl(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(rows)} train questions, {len(done)} already done, {len(todo)} to go")
    if not todo:
        return

    gen = Generator(args.teacher, backend=args.backend, batch_size=args.batch_size,
                    load_in_4bit=args.load_in_4bit, seed=args.seed)
    stats = {"questions": 0, "with_teacher_solution": 0, "solutions": 0, "gold_fallback": 0}
    for start in range(0, len(todo), args.chunk):
        chunk = todo[start : start + args.chunk]
        prompts = [render_prompt(gen.tok, r["question"]) for r in chunk]
        outs = gen.generate(prompts, n=args.num_samples, temperature=args.temperature,
                            top_p=args.top_p, max_new_tokens=args.max_new_tokens)
        records = []
        for r, samples in zip(chunk, outs):
            n_correct = sum(is_correct(s["text"], r["answer"]) for s in samples)
            sols = select_solutions(samples, r["answer"], args.keep_per_question,
                                    args.max_solution_tokens, rng)
            source = "teacher" if sols else "none"
            if not sols and args.fallback_gold:
                sols, source = [gold_solution_as_cot(r["reference"])], "gold"
                stats["gold_fallback"] += 1
            stats["questions"] += 1
            stats["with_teacher_solution"] += int(source == "teacher")
            stats["solutions"] += len(sols)
            # Written even when empty, so a resumed run does not sample it again.
            records.append({
                "id": r["id"],
                "question": r["question"],
                "answer": r["answer"],
                "solutions": sols,
                "source": source,
                "teacher_pass_rate": n_correct / len(samples),
                "teacher": args.teacher,
            })
        append_jsonl(args.out, records)
        print(f"[{start + len(chunk)}/{len(todo)}] {stats}")
    print("done:", stats)


if __name__ == "__main__":
    main()
