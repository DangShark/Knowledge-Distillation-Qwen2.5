# Knowledge Distillation for Mathematical Reasoning
## Distilling Qwen2.5-7B into Qwen2.5-0.5B on GSM8K

## Overview
This project studies knowledge distillation (KD) as a practical method to transfer
mathematical reasoning capability from a large language model (LLM) to a compact model.
The goal is to improve reasoning performance while significantly reducing computational
and memory requirements.

We distill Qwen2.5-7B-Instruct (teacher) into Qwen2.5-0.5B-Instruct (student) and evaluate
the distilled model on the GSM8K benchmark for grade-school mathematical reasoning.

The proposed approach combines Chain-of-Thought (CoT) supervision with token-level
Top-K logit distillation, leading to clear improvements over standard instruction tuning.

---

## Version 2 pipeline (`kd/`)

A rewrite of the original notebooks, built so that every reported gain can be defended:
same evaluation code for all models, model selection on a held-out dev split, paired
significance tests on the test set.

### What changed and why

| Area | v1 (notebooks) | v2 (`kd/`) |
|---|---|---|
| Baselines | Base / Instruct numbers taken from the Qwen report | Re-measured with the same harness as the students (`kd.evaluate`) |
| Model selection | Test set | Dev split: 500 questions held out from GSM8K train |
| Significance | None | Paired bootstrap CI + exact McNemar test (`kd.compare`) |
| End of answer | `<|im_end|>` not trained → model repeats `#### n` | End-of-turn token is supervised |
| Prompt/answer boundary | String concat merged `\n` + `\n` into one token not seen at inference | Prompt and answer tokenized separately |
| Answer parsing | Fell back to the last number in the text | No fallback: an answer must be stated with `####` |
| Decoding | HF defaults from Qwen's generation config (repetition penalty 1.1) | Plain greedy / plain sampling everywhere |
| Teacher data | T = 0.2, 6 samples, keep the single *shortest* correct one | T = 0.8, 16 samples, keep up to 4 *distinct* correct ones; reference solution when the teacher fails |
| White-box KD | Offline top-10 logits on teacher text (near one-hot targets) | Full-vocabulary KD with the teacher online; on-policy (student-generated text) or offline |
| Optional RL | — | GRPO with a correctness reward, reported as a separate row |

### Layout

```
kd/common.py         prompt, answer parsing, data splits, tokenization with label masking
kd/generation.py     batched generation (vLLM if installed, else transformers)
kd/generate_data.py  Stage 0: sample and verify teacher solutions (resumable)
kd/sft.py            Stage 1: SFT on teacher solutions
kd/losses.py         forward KL / reverse KL / generalized JSD over the full vocabulary
kd/distill.py        Stage 2: GKD-style distillation, --lambda_onpolicy in [0, 1]
kd/grpo.py           Stage 3 (optional): GRPO with a verifiable reward
kd/evaluate.py       one evaluation protocol for every model; per-question predictions
kd/compare.py        accuracy CIs, paired bootstrap, McNemar
tests/               unit tests (pytest -q tests)
run_pipeline_colab.ipynb   the full experiment, cell by cell
```

### Running on Colab

Open `run_pipeline_colab.ipynb` on an A100 runtime and run it top to bottom; it skips steps
whose outputs already exist on Google Drive. Step-by-step guide (Vietnamese):
[HUONG_DAN_COLAB.md](HUONG_DAN_COLAB.md).

### Quick start

```bash
pip install -r requirements.txt vllm
python -m pytest -q tests

python -m kd.evaluate --model Qwen/Qwen2.5-0.5B-Instruct --split test --out results/instruct_test
python -m kd.generate_data --teacher Qwen/Qwen2.5-7B-Instruct --out data/teacher7b.jsonl --fallback_gold
python -m kd.sft --data data/teacher7b.jsonl --out ckpt/sft
python -m kd.distill --student ckpt/sft --data data/teacher7b.jsonl --out ckpt/kd_onpolicy --lambda_onpolicy 1
python -m kd.evaluate --model ckpt/kd_onpolicy/best --split test --out results/kd_onpolicy_test
python -m kd.compare results/instruct_test.jsonl results/kd_onpolicy_test.jsonl
```

Hardware: an A100 (40/80 GB) runs everything with the 7B teacher in bf16. On 16 GB GPUs
use `--load_in_4bit` / `--teacher_4bit` (lower teacher quality; say so when reporting).
GPUs without bf16 (T4, P100) fall back to fp16 with loss scaling automatically.

Known harmless warning: transformers 4.57 prints "tokenizer ... with an incorrect regex
pattern ... fix_mistral_regex" when loading a saved checkpoint. For these Qwen2.5
checkpoints the tokenization was checked to be identical to the original tokenizer.

### Experiment plan (v2 results, GSM8K test, 0-shot greedy, same harness)

| # | Model | What it isolates | Accuracy | Δ vs previous row (95% CI, McNemar p) |
|---|---|---|---|---|
| B0 | Qwen2.5-0.5B-Instruct | starting point | | |
| B1 | + SFT, 1 solution / question | v1 data recipe with the bugs fixed | | |
| B2 | + SFT, ≤ 4 diverse solutions | teacher-data diversity | | |
| B3 | B2 + offline full-vocab KD | white-box KD on teacher text | | |
| B4 | B2 + on-policy KD | white-box KD on student text | | |
| B5 | B4 + GRPO (optional) | RL on top of distillation | | |
| — | Qwen2.5-7B-Instruct (teacher) | upper reference | | |

Majority voting (maj@8) goes in a separate table.

---

## Objectives
- Compress a large reasoning-capable LLM into a smaller student model
- Preserve structured, multi-step mathematical reasoning
- Improve GSM8K accuracy under strict model capacity constraints
- Demonstrate the effectiveness of token-level knowledge transfer

---

## Key Contributions
- A two-stage distillation framework for reasoning-centric LLMs
- Integration of CoT-based black-box distillation and white-box Top-K logit KD
- Empirical evidence that transferring token-level uncertainty improves reasoning
- Efficient distillation using only Top-K teacher logits instead of full vocabulary

---

## Methodology

### Stage 0: Chain-of-Thought Generation
- Use the teacher model to generate multiple CoT solutions per GSM8K problem
- Enforce a strict output format with a final numeric answer marked by `####`
- Filter solutions by exact numeric correctness
- Retain one verified CoT per problem for training

### Stage 1: Black-Box Distillation (Supervised Fine-Tuning)
- Train the student using supervised fine-tuning on verified teacher CoT solutions
- Apply loss only on completion tokens (prompt tokens are masked)
- Objective: learn structured reasoning behavior from the teacher

### Stage 2: White-Box Distillation (Top-K Logit Distillation)
- Extract teacher Top-M logits offline for each decoding step
- Align teacher and student vocabularies at token level
- Retain Top-K aligned tokens and discard the rest
- Minimize KL divergence between teacher and student Top-K distributions
- Combine SFT loss and KD loss with a linear warm-up schedule

The final training objective is:
L = L_SFT + α · L_KD

---

## Experimental Setup

### Dataset
- GSM8K (grade-school mathematical reasoning)

### Models
- Teacher: Qwen2.5-7B-Instruct
- Student: Qwen2.5-0.5B-Instruct

### Training Configuration
Stage 1 (SFT):
- Epochs: 3
- Learning rate: 2e-5
- Effective batch size: 32

Stage 2 (KD):
- Epochs: 3
- Learning rate: 5e-6
- Effective batch size: 32
- Top-M = 25, Top-K = 10
- Distillation temperature T = 2.0
- KD weight α = 0.35 (linear warm-up)

Evaluation is performed using greedy decoding on the GSM8K test set.

---

## Results (v1)

> Caveat: the Base and Instruction rows are the numbers reported by the Qwen team, not
> re-measured with this project's prompt and parser, so the gap to the distilled model is
> not a controlled comparison. v2 re-measures every row with one harness (see above).

| Model                         | GSM8K Accuracy |
|------------------------------|---------------|
| Qwen2.5-0.5B (Base)          | 41.6%         |
| Qwen2.5-0.5B (Instruction)   | 49.6%         |
| Qwen2.5-0.5B (Distilled)     | 52.2%         |
| Qwen2.5-7B (Teacher)         | 85.4%         |

The distilled student model outperforms instruction tuning alone while being
significantly smaller than the teacher model.

---

## Analysis
- CoT supervision stabilizes multi-step reasoning trajectories
- Top-K token-level distillation transfers the teacher’s uncertainty structure
- Most teacher probability mass is concentrated in a small set of tokens
- Selective Top-K distillation preserves informative signals efficiently
- Improvements reflect genuine reasoning gains, not just formatting effects

---

## Limitations
- Evaluation focuses on final-answer accuracy, not reasoning faithfulness
- Filtering by numeric correctness may bias training toward easier examples
- Optimal Top-K value may vary across tasks and domains

---

## Future Work
- Ablation studies on CoT supervision and Top-K distillation
- Evaluation on additional reasoning benchmarks
- Adaptive selection of K for high-entropy decoding steps
- Improved vocabulary alignment strategies

---

## References
- Hinton et al., "Distilling the Knowledge in a Neural Network", 2015
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", 2023
- Gu et al., "MiniLLM: Knowledge Distillation of Large Language Models", 2025
- Qwen Team, "Qwen2.5 Technical Report", 2025

---

## Author
Bui Hai Dang  
Vietnam National University – University of Engineering and Technology  
Institute for Artificial Intelligence
