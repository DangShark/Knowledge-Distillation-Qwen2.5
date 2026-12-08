"""Stage 3 (optional): GRPO with a verifiable reward (1 if the final answer is right).

  python -m kd.grpo --model ckpt/kd_onpolicy/best --out ckpt/grpo

Run it after distillation and report it as a separate row: it is reinforcement learning,
not distillation, and an interviewer will (rightly) ask which part gave which gain.
"""
from __future__ import annotations

import argparse
from decimal import Decimal

import torch

from .common import build_messages, extract_answer, load_gsm8k, set_seed


def _text(completion):
    if isinstance(completion, list):  # conversational format: [{"role": "assistant", "content": ...}]
        return completion[-1]["content"]
    return completion


def correctness_reward(completions, answer, **kwargs):
    out = []
    for c, gold in zip(completions, answer):
        pred = extract_answer(_text(c))
        out.append(1.0 if pred is not None and Decimal(pred) == Decimal(gold) else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--lr", type=float, default=1e-6)
    ap.add_argument("--beta", type=float, default=0.04, help="KL penalty to the starting model")
    ap.add_argument("--num_generations", type=int, default=8)
    ap.add_argument("--batch_size", type=int, default=16, help="completions per device per step")
    ap.add_argument("--grad_accum", type=int, default=4)
    ap.add_argument("--max_completion_length", type=int, default=400)
    ap.add_argument("--max_steps", type=int, default=500)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--use_vllm", action="store_true")
    ap.add_argument("--trainer_dir", default=None,
                    help="scratch dir for checkpoints (default: <out>_trainer); use local disk on Colab")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    set_seed(args.seed)
    rows = load_gsm8k("train")
    ds = Dataset.from_list([{"prompt": build_messages(r["question"]), "answer": r["answer"]} for r in rows])

    bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    cfg = GRPOConfig(
        output_dir=args.trainer_dir or args.out + "_trainer",
        # fp32 master weights: with lr 1e-6, updates to bf16 weights would round to zero
        model_init_kwargs={"dtype": "float32"},
        learning_rate=args.lr,
        lr_scheduler_type="constant_with_warmup",
        warmup_steps=10,
        beta=args.beta,
        num_generations=args.num_generations,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_prompt_length=512,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=1.0,
        top_k=0,
        repetition_penalty=1.0,
        max_steps=args.max_steps,
        logging_steps=5,
        save_steps=100,
        save_total_limit=2,
        bf16=bf16,
        fp16=torch.cuda.is_available() and not bf16,
        gradient_checkpointing=torch.cuda.is_available(),
        use_vllm=args.use_vllm,
        vllm_mode="colocate",
        report_to=[],
        seed=args.seed,
    )
    trainer = GRPOTrainer(model=args.model, reward_funcs=[correctness_reward], args=cfg, train_dataset=ds)
    trainer.train()
    trainer.model.to(torch.bfloat16)
    trainer.model.config.dtype = "bfloat16"
    trainer.save_model(args.out)
    trainer.processing_class.save_pretrained(args.out)
    print("saved", args.out)


if __name__ == "__main__":
    main()
