"""Stage 2: white-box distillation with the teacher running online, GKD-style.

Each micro-batch, with probability --lambda_onpolicy the student samples its own
solutions and the teacher scores every token of them (on-policy); otherwise the batch
uses the stored teacher solutions (off-policy, i.e. classic token-level KD).
The loss is a divergence between the full next-token distributions of the two models.

  lambda_onpolicy = 0   -> full-vocabulary offline KD on teacher text (ablation)
  lambda_onpolicy = 1   -> pure on-policy distillation (main method)

  python -m kd.distill --student ckpt/sft --teacher Qwen/Qwen2.5-7B-Instruct \
      --data data/teacher7b.jsonl --out ckpt/kd_onpolicy

Why on-policy: on its own sampled text the teacher is almost always confident (a near
one-hot target), so offline KD adds little beyond SFT. On text the *student* writes, the
teacher's distribution says how to recover exactly where the student goes wrong.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from decimal import Decimal

import torch
import torch.nn.functional as F

from .generation import real_vocab_only
from .common import (
    encode_example,
    extract_answer,
    load_gsm8k,
    read_jsonl,
    render_prompt,
    set_seed,
    stop_token_ids,
)
from .losses import distill_loss


PRECISION = "auto"  # set from --precision


def amp_dtype():
    if not torch.cuda.is_available():
        return None
    if PRECISION == "fp16":
        return torch.float16
    if PRECISION == "bf16":
        return torch.bfloat16
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_records(paths):
    recs = []
    for p in paths:
        recs.extend(r for r in read_jsonl(p) if r["solutions"])
    return recs


@torch.no_grad()
def sample_completions(model, tok, prompt_ids, stop_ids, max_new_tokens, temperature):
    """Left-pad prompts, sample one completion each; return completion ids (with the stop
    token if the sample finished) and whether each finished."""
    device = next(model.parameters()).device
    L = max(len(p) for p in prompt_ids)
    ids = torch.full((len(prompt_ids), L), tok.pad_token_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    for i, p in enumerate(prompt_ids):
        ids[i, L - len(p) :] = torch.tensor(p)
        att[i, L - len(p) :] = 1
    was_training = model.training
    model.eval()
    with torch.autocast("cuda", dtype=amp_dtype(), enabled=amp_dtype() is not None):
        out = model.generate(
            input_ids=ids.to(device),
            attention_mask=att.to(device),
            do_sample=True,
            temperature=temperature,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,  # sample from the student's own distribution
            logits_processor=real_vocab_only(tok),
            max_new_tokens=max_new_tokens,
            eos_token_id=stop_ids,
            pad_token_id=tok.pad_token_id,
            use_cache=True,
        )
    model.train(was_training)
    comps, finished = [], []
    for row in out[:, L:].tolist():
        cut, fin = len(row), False
        for j, t in enumerate(row):
            if t in stop_ids:
                cut, fin = j + 1, True  # keep the stop token: the student must learn to stop
                break
        comps.append(row[:cut])
        finished.append(fin)
    return comps, finished


def selected_logits(model, ids, att, sel):
    """Logits only at positions sel ([B, T-1] mask over 'predicts the next token').

    Runs the decoder, keeps the selected hidden states, then applies lm_head: the full
    [B, T, ~152k] logits tensor (prompt positions included) is never materialised.
    """
    hidden = model.get_decoder()(input_ids=ids, attention_mask=att).last_hidden_state
    hidden = hidden[:, :-1][sel]
    return model.get_output_embeddings()(hidden)


def save_bf16(model, tok, path):
    """Save a bf16 copy (half the size) without touching the fp32 weights being trained."""
    tmp = copy.deepcopy(model).to(torch.bfloat16)
    tmp.config.use_cache = True
    tmp.save_pretrained(path)
    tok.save_pretrained(path)
    del tmp


def build_batch(prompt_ids, comp_ids, pad_id):
    seqs = [p + c for p, c in zip(prompt_ids, comp_ids)]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    att = torch.zeros_like(ids)
    lab = torch.full_like(ids, -100)
    for i, (p, c) in enumerate(zip(prompt_ids, comp_ids)):
        n = len(p) + len(c)
        ids[i, :n] = torch.tensor(p + c)
        att[i, :n] = 1
        lab[i, len(p) : n] = torch.tensor(c)
    return ids, att, lab


@torch.no_grad()
def dev_accuracy(model, tok, rows, stop_ids, batch_size=64, max_new_tokens=512):
    """Greedy 0-shot accuracy on held-out dev questions (for checkpoint selection only)."""
    device = next(model.parameters()).device
    was_training = model.training
    model.eval()
    correct = 0
    for s in range(0, len(rows), batch_size):
        chunk = rows[s : s + batch_size]
        prompts = [render_prompt(tok, r["question"]) for r in chunk]
        tok.padding_side = "left"
        enc = tok(prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.autocast("cuda", dtype=amp_dtype(), enabled=amp_dtype() is not None):
            out = model.generate(**enc, do_sample=False, temperature=None, top_p=None, top_k=None,
                                 repetition_penalty=1.0, logits_processor=real_vocab_only(tok),
                                 max_new_tokens=max_new_tokens, eos_token_id=stop_ids,
                                 pad_token_id=tok.pad_token_id, use_cache=True)
        for r, row in zip(chunk, out[:, enc["input_ids"].shape[1] :]):
            pred = extract_answer(tok.decode(row, skip_special_tokens=True))
            correct += int(pred is not None and Decimal(pred) == Decimal(r["answer"]))
    tok.padding_side = "right"
    model.train(was_training)
    return correct / len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", required=True, help="usually the SFT checkpoint")
    ap.add_argument("--teacher", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--data", nargs="+", required=True, help="generate_data outputs (prompts + teacher solutions)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lambda_onpolicy", type=float, default=1.0)
    ap.add_argument("--divergence", default="rkl", choices=["fkl", "rkl", "jsd"])
    ap.add_argument("--beta", type=float, default=0.5, help="only for jsd")
    ap.add_argument("--kd_temperature", type=float, default=1.0)
    ap.add_argument("--sft_weight", type=float, default=0.0, help="extra CE on off-policy batches")
    ap.add_argument("--gen_temperature", type=float, default=1.0)
    ap.add_argument("--max_new_tokens", type=int, default=400)
    ap.add_argument("--gen_batch_size", type=int, default=64,
                    help="student sequences per generate() call for on-policy sampling")
    ap.add_argument("--max_len", type=int, default=1024)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-6)
    ap.add_argument("--warmup_steps", type=int, default=20)
    ap.add_argument("--max_steps", type=int, default=500, help="optimizer steps")
    ap.add_argument("--eval_every", type=int, default=100)
    ap.add_argument("--eval_limit", type=int, default=500, help="dev questions per eval (500 = all)")
    ap.add_argument("--teacher_4bit", action="store_true", help="for GPUs < 40GB")
    ap.add_argument("--gradient_checkpointing", action="store_true")
    ap.add_argument("--precision", default="auto", choices=["auto", "bf16", "fp16"],
                    help="auto = bf16 if the GPU supports it (A100, L4), else fp16 (T4, P100)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    global PRECISION
    PRECISION = args.precision

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    set_seed(args.seed)
    rng = random.Random(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dt = amp_dtype()

    tok = AutoTokenizer.from_pretrained(args.student)
    tok.padding_side = "right"
    stop_ids = stop_token_ids(tok)
    vocab = len(tok)

    student = AutoModelForCausalLM.from_pretrained(args.student, dtype=torch.float32).to(device)
    if args.gradient_checkpointing:
        student.gradient_checkpointing_enable()
    student.train()

    tkw = {"dtype": dt or torch.float32}
    if args.teacher_4bit:
        tkw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                        bnb_4bit_compute_dtype=dt)
        tkw["device_map"] = {"": 0}
    teacher = AutoModelForCausalLM.from_pretrained(args.teacher, **tkw)
    if not args.teacher_4bit:
        teacher = teacher.to(device)
    teacher.eval().requires_grad_(False)
    if len(AutoTokenizer.from_pretrained(args.teacher)) != vocab:
        raise ValueError("teacher and student tokenizers differ; this script assumes a shared vocabulary")

    records = load_records(args.data)
    dev_rows = load_gsm8k("dev")[: args.eval_limit]
    print(f"{len(records)} training questions, {len(dev_rows)} dev questions")

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.0, betas=(0.9, 0.95))

    def lr_at(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        prog = (step - args.warmup_steps) / max(1, args.max_steps - args.warmup_steps)
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    scaler = torch.amp.GradScaler("cuda", enabled=dt == torch.float16)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train_log.jsonl")
    with open(os.path.join(args.out, "kd_run_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)

    best = -1.0
    if args.eval_every > 0:
        best = dev_accuracy(student, tok, dev_rows, stop_ids)
        print(f"step 0 dev_acc={best:.4f}")
        with open(log_path, "a") as f:
            f.write(json.dumps({"step": 0, "dev_acc": best}) + "\n")
        save_bf16(student, tok, os.path.join(args.out, "best"))

    t0 = time.time()
    for step in range(args.max_steps):
        logs = {"loss": 0.0, "kd": 0.0, "onpolicy": 0, "gen_len": [], "gen_correct": [], "gen_finished": []}
        # Plan all micro-batches of this optimizer step first, then sample every on-policy
        # completion in large generate() calls: decoding a 0.5B model is latency-bound, so
        # 64 sequences cost about as much wall-clock time as 8. The student does not change
        # within a step, so this is the same algorithm, just faster.
        plan = []
        for _ in range(args.grad_accum):
            batch = rng.sample(records, args.batch_size)
            prompt_ids = [tok(render_prompt(tok, r["question"]), add_special_tokens=False)["input_ids"]
                          for r in batch]
            plan.append((batch, prompt_ids, rng.random() < args.lambda_onpolicy))
        gen_prompts = [p for _, pids, onp in plan if onp for p in pids]
        gen_out = []
        for i in range(0, len(gen_prompts), args.gen_batch_size):
            c, fin = sample_completions(student, tok, gen_prompts[i : i + args.gen_batch_size], stop_ids,
                                        args.max_new_tokens, args.gen_temperature)
            gen_out.extend(zip(c, fin))
        gen_iter = iter(gen_out)

        for batch, prompt_ids, onpolicy in plan:
            if onpolicy:
                pairs = [next(gen_iter) for _ in prompt_ids]
                comp_ids = [c for c, _ in pairs]
                logs["onpolicy"] += 1
                logs["gen_len"] += [len(c) for c in comp_ids]
                logs["gen_finished"] += [f for _, f in pairs]
                for r, c in zip(batch, comp_ids):
                    pred = extract_answer(tok.decode(c, skip_special_tokens=True))
                    logs["gen_correct"].append(pred is not None and Decimal(pred) == Decimal(r["answer"]))
            else:
                comp_ids = []
                for r, p in zip(batch, prompt_ids):
                    enc = encode_example(tok, r["question"], rng.choice(r["solutions"]), args.max_len)
                    comp_ids.append(enc["input_ids"][len(p):] if enc else [stop_ids[0]])
            # cap total length
            comp_ids = [c[: max(1, args.max_len - len(p))] for p, c in zip(prompt_ids, comp_ids)]
            bad = max(max(c) for c in comp_ids)
            if bad >= vocab:
                raise RuntimeError(f"completion contains token id {bad} outside the vocabulary ({vocab})")
            ids, att, lab = build_batch(prompt_ids, comp_ids, tok.pad_token_id)
            ids, att, lab = ids.to(device), att.to(device), lab.to(device)
            sel = lab[:, 1:] != -100  # positions whose next token is a completion token

            with torch.no_grad(), torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                t_logits = selected_logits(teacher, ids, att, sel)
            with torch.autocast("cuda", dtype=dt, enabled=dt is not None):
                s_logits = selected_logits(student, ids, att, sel)
            kd = distill_loss(s_logits, t_logits, vocab, args.divergence, args.beta, args.kd_temperature)
            loss = kd
            if not onpolicy and args.sft_weight > 0:
                ce = F.cross_entropy(s_logits[:, :vocab].float(), lab[:, 1:][sel])
                loss = loss + args.sft_weight * ce
            scaler.scale(loss / args.grad_accum).backward()
            logs["loss"] += loss.item() / args.grad_accum
            logs["kd"] += kd.item() / args.grad_accum
            del t_logits, s_logits

        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item()
        scaler.step(opt)
        scaler.update()
        opt.zero_grad(set_to_none=True)
        sched.step()

        rec = {
            "step": step + 1,
            "loss": round(logs["loss"], 5),
            "kd": round(logs["kd"], 5),
            "grad_norm": round(gnorm, 3),
            "lr": sched.get_last_lr()[0],
            "onpolicy_microbatches": logs["onpolicy"],
            "elapsed_min": round((time.time() - t0) / 60, 1),
        }
        if logs["gen_len"]:
            rec["gen_len"] = sum(logs["gen_len"]) / len(logs["gen_len"])
            rec["gen_acc"] = sum(logs["gen_correct"]) / len(logs["gen_correct"])
            rec["gen_finished"] = sum(logs["gen_finished"]) / len(logs["gen_finished"])
        if args.eval_every > 0 and (step + 1) % args.eval_every == 0:
            acc = dev_accuracy(student, tok, dev_rows, stop_ids)
            rec["dev_acc"] = acc
            if acc > best:
                best = acc
                save_bf16(student, tok, os.path.join(args.out, "best"))
                rec["saved_best"] = True
        print(json.dumps(rec))
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    save_bf16(student, tok, os.path.join(args.out, "last"))
    if args.eval_every > 0:
        print(f"done. best dev_acc={best:.4f} -> {os.path.join(args.out, 'best')}")
    else:
        print(f"done (no dev eval) -> {os.path.join(args.out, 'last')}")


if __name__ == "__main__":
    main()
