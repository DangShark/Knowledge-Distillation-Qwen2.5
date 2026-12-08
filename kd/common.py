"""Shared pieces used by every stage: prompts, answer parsing, data splits, tokenization.

Every stage (teacher sampling, SFT, distillation, GRPO, evaluation) must build prompts
and parse answers with the functions in this file, so that results are comparable.
"""
from __future__ import annotations

import json
import os
import random
import re
from decimal import Decimal, InvalidOperation
from typing import Dict, Iterable, Iterator, List, Optional, Sequence

# --------------------------------------------------------------------------------------
# Prompt
# --------------------------------------------------------------------------------------
# One prompt for teacher sampling, training, distillation and evaluation. The teacher
# scores student text under exactly the prompt the student sees, which is what makes
# token-level KD meaningful.
SYSTEM_PROMPT = (
    "You are a careful math tutor. Solve the problem step by step, "
    "writing every calculation explicitly. "
    "On the last line, write the final answer as: #### <number>"
)

# Four GSM8K-train exemplars, written in the target format (used only for n_shot > 0).
FEW_SHOT_EXAMPLES = [
    (
        "Natalia sold clips to 48 of her friends in April, and then she sold half as many "
        "clips in May. How many clips did Natalia sell altogether in April and May?",
        "In May she sold 48 / 2 = 24 clips.\n"
        "Altogether she sold 48 + 24 = 72 clips.\n"
        "#### 72",
    ),
    (
        "Weng earns $12 an hour for babysitting. Yesterday, she just did 50 minutes of "
        "babysitting. How much did she earn?",
        "She earns 12 / 60 = 0.2 dollars per minute.\n"
        "For 50 minutes she earns 0.2 * 50 = 10 dollars.\n"
        "#### 10",
    ),
    (
        "Betty is saving money for a new wallet which costs $100. Betty has only half of the "
        "money she needs. Her parents decided to give her $15 for that purpose, and her "
        "grandparents twice as much as her parents. How much more money does Betty need to "
        "buy the wallet?",
        "Betty has 100 / 2 = 50 dollars.\n"
        "Her grandparents give her 15 * 2 = 30 dollars.\n"
        "Now she has 50 + 15 + 30 = 95 dollars.\n"
        "She still needs 100 - 95 = 5 dollars.\n"
        "#### 5",
    ),
    (
        "Julie is reading a 120-page book. Yesterday, she was able to read 12 pages and "
        "today, she read twice as many pages as yesterday. If she wants to read half of the "
        "remaining pages tomorrow, how many pages should she read?",
        "Today she read 12 * 2 = 24 pages.\n"
        "So far she has read 12 + 24 = 36 pages.\n"
        "Remaining pages: 120 - 36 = 84.\n"
        "Tomorrow she should read 84 / 2 = 42 pages.\n"
        "#### 42",
    ),
]


def build_messages(question: str, n_shot: int = 0) -> List[Dict[str, str]]:
    msgs = [{"role": "system", "content": SYSTEM_PROMPT}]
    for q, a in FEW_SHOT_EXAMPLES[:n_shot]:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": a})
    msgs.append({"role": "user", "content": question.strip()})
    return msgs


def render_prompt(tokenizer, question: str, n_shot: int = 0) -> str:
    return tokenizer.apply_chat_template(
        build_messages(question, n_shot), tokenize=False, add_generation_prompt=True
    )


def stop_token_ids(tokenizer) -> List[int]:
    """<|im_end|> ends an assistant turn in Qwen chat models; also stop at the EOS token."""
    ids = []
    for tok in ("<|im_end|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok)
        if tid is not None and tid != tokenizer.unk_token_id and tid not in ids:
            ids.append(tid)
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in ids:
        ids.append(tokenizer.eos_token_id)
    return ids


def end_of_turn_id(tokenizer) -> int:
    return stop_token_ids(tokenizer)[0]


def encode_example(tokenizer, question: str, solution: str, max_len: int, n_shot: int = 0):
    """Token ids for prompt + solution + <|im_end|>, and labels that mask the prompt.

    Prompt and solution are tokenized separately and concatenated. At inference the model
    sees exactly the prompt ids and then generates, so this reproduces that boundary
    (concatenating strings first would merge 'assistant\\n' + '\\n' into one token).
    The end-of-turn token is supervised, so the model learns to stop after '#### n'.
    Returns None when nothing from the solution fits in max_len.
    """
    prompt_ids = tokenizer(render_prompt(tokenizer, question, n_shot), add_special_tokens=False)[
        "input_ids"
    ]
    sol_ids = tokenizer(solution.strip(), add_special_tokens=False)["input_ids"]
    sol_ids = sol_ids + [end_of_turn_id(tokenizer)]
    room = max_len - len(prompt_ids)
    if room <= 1:
        return None
    sol_ids = sol_ids[:room]
    input_ids = prompt_ids + sol_ids
    labels = [-100] * len(prompt_ids) + sol_ids
    return {"input_ids": input_ids, "labels": labels, "prompt_len": len(prompt_ids)}


# --------------------------------------------------------------------------------------
# Answer parsing
# --------------------------------------------------------------------------------------
_NUM = r"[-+]?\$?\s*\d[\d,]*(?:\.\d+)?"
HASH_RE = re.compile(r"####\s*(" + _NUM + r")")
BOXED_RE = re.compile(r"\\boxed\{\s*(" + _NUM + r")\s*\}")
ANY_NUM_RE = re.compile(_NUM)


def normalize_number(s: Optional[str]) -> Optional[str]:
    """'1,234.50' -> '1234.5', '$18' -> '18', '-3.0' -> '-3'. None if not a number."""
    if s is None:
        return None
    s = str(s).strip().replace("\u2212", "-").replace("$", "").replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    if not s:
        return None
    try:
        d = Decimal(s)
    except (InvalidOperation, ValueError):
        return None
    if d == d.to_integral_value():
        return str(int(d))
    return format(d.normalize(), "f")


def extract_answer(text: str, lenient: bool = False) -> Optional[str]:
    """Final answer of a model completion.

    Order: first '#### n' (the answer the model committed to), then '\\boxed{n}'.
    Strict mode (the headline metric) has NO fallback: a completion that never states an
    answer counts as wrong, for every model alike. lenient=True falls back to the last
    number in the text; it is reported as a secondary metric to show that a gain is not
    only the student learning the output format.
    """
    if text is None:
        return None
    m = HASH_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    m = BOXED_RE.search(text)
    if m:
        return normalize_number(m.group(1))
    if lenient:
        nums = ANY_NUM_RE.findall(text)
        if nums:
            return normalize_number(nums[-1])
    return None


def gold_answer(gsm8k_answer_field: str) -> str:
    m = HASH_RE.search(gsm8k_answer_field)
    if not m:
        raise ValueError(f"GSM8K answer without ####: {gsm8k_answer_field[-80:]!r}")
    return normalize_number(m.group(1))


def is_correct(completion: str, gold: str) -> bool:
    pred = extract_answer(completion)
    return pred is not None and Decimal(pred) == Decimal(gold)


def trim_after_answer(text: str) -> str:
    """Keep text up to and including the line holding the first '#### n'."""
    m = HASH_RE.search(text)
    if not m:
        return text.strip()
    end = text.find("\n", m.end())
    return (text if end == -1 else text[:end]).strip()


def gold_solution_as_cot(gsm8k_answer_field: str) -> str:
    """GSM8K reference solution with the <<calc>> annotations removed, in our format."""
    body, _, ans = gsm8k_answer_field.partition("####")
    body = re.sub(r"<<[^>]*>>", "", body).strip()
    return f"{body}\n#### {normalize_number(ans)}"


# --------------------------------------------------------------------------------------
# Data splits
# --------------------------------------------------------------------------------------
DEV_SIZE = 500
SPLIT_SEED = 1234


def load_gsm8k(split: str, dev_size: int = DEV_SIZE, seed: int = SPLIT_SEED) -> List[Dict]:
    """split in {'train', 'dev', 'test'}.

    'dev' is a fixed random slice of the official train split, held out from every
    training stage. Tune hyper-parameters and pick checkpoints on dev; touch test once.
    """
    from datasets import load_dataset

    if split == "test":
        ds = load_dataset("openai/gsm8k", "main", split="test")
        idxs = list(range(len(ds)))
        prefix = "test"
    else:
        ds = load_dataset("openai/gsm8k", "main", split="train")
        idxs = list(range(len(ds)))
        rng = random.Random(seed)
        rng.shuffle(idxs)
        dev = sorted(idxs[:dev_size])
        train = sorted(idxs[dev_size:])
        if split == "dev":
            idxs = dev
        elif split == "train":
            idxs = train
        else:
            raise ValueError(f"unknown split {split!r}")
        prefix = "train"
    rows = []
    for i in idxs:
        ex = ds[i]
        rows.append(
            {
                "id": f"{prefix}_{i:05d}",
                "question": ex["question"],
                "answer": gold_answer(ex["answer"]),
                "reference": ex["answer"],
            }
        )
    return rows


# --------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------
def read_jsonl(path: str) -> Iterator[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def append_jsonl(path: str, rows: Iterable[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_solution_pairs(paths: Sequence[str]) -> List[Dict]:
    """Flatten teacher-data files into (question, solution) training pairs."""
    pairs = []
    for p in paths:
        for r in read_jsonl(p):
            for s in r["solutions"]:
                pairs.append({"id": r["id"], "question": r["question"], "answer": r["answer"], "solution": s})
    return pairs


def set_seed(seed: int) -> None:
    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_dtype():
    import torch

    if torch.cuda.is_available():
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32
