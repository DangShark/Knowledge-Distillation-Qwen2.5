# Knowledge Distillation for Mathematical Reasoning

## Distilling Qwen2.5-7B-Instruct into Qwen2.5-0.5B-Instruct on GSM8K

A controlled study of which parts of a standard reasoning-distillation recipe actually move
GSM8K accuracy for a 0.5B student. Every model, including the off-the-shelf student and the
teacher, is evaluated with one harness; checkpoints are chosen on a held-out dev split; every
difference is tested with paired statistics on the 1319 test questions.

Paper: [Knowledge_Distillation_LLM.pdf](Knowledge_Distillation_LLM.pdf) (source in [`paper/`](paper/)).

---

## Results

GSM8K test, n = 1319, 0-shot, greedy, same prompt and parser for every row.
**Strict**: the answer must follow `####`. **Lenient**: falls back to the last number in the output,
so it does not reward the output format. Brackets: 95% Wilson interval.

| Model | Strict | Lenient | No answer |
|---|---|---|---|
| Qwen2.5-0.5B-Instruct (student, 0-shot) | 40.2 [37.6, 42.9] | 48.1 | 21.0% |
| Qwen2.5-0.5B-Instruct (student, 4-shot) | 38.9 [36.3, 41.6] | 40.7 | 6.5% |
| SFT, 1 teacher solution / question | 52.1 [49.4, 54.8] | 52.1 | 4.9% |
| **SFT, ≤ 4 teacher solutions / question** (seeds 42 / 43) | **55.0 / 55.2** | 55.1 / 55.3 | 3.8% / 3.3% |
| SFT + offline full-vocabulary KD (FKL) | 55.0 [52.3, 57.7] | 55.2 | 3.7% |
| SFT + on-policy KD (RKL) (seeds 42 / 43) | 57.6 / 55.0 | 57.8 / 55.3 | 5.8% / 5.1% |
| SFT + on-policy KD, majority vote of 8 samples | 65.5 (pass@8 79.3) | – | – |
| Teacher: Qwen2.5-7B-Instruct | 89.2 [87.4, 90.7] | 89.5 | 3.0% |

Paired comparisons (Δ in points, paired-bootstrap 95% CI, exact McNemar p):

| Comparison | Δ strict | p | Δ lenient | p |
|---|---|---|---|---|
| Instruct → SFT-4 (seed 42) | +14.9 [+12.0, +17.7] | 1.7e-23 | +7.1 | 5.0e-7 |
| Instruct → SFT-4 (seed 43) | +15.0 [+12.1, +17.8] | 7.7e-24 | +7.3 | 1.5e-7 |
| SFT-1 → SFT-4 | +3.0 [+0.5, +5.5] | 0.023 | +3.0 | 0.020 |
| SFT-4 → offline KD | +0.0 [−2.4, +2.4] | 1.00 | +0.1 | 1.00 |
| SFT-4 → on-policy KD (seed 42) | +2.6 [+0.1, +5.1] | 0.046 | +2.7 | 0.040 |
| SFT-4 → on-policy KD (seed 43) | −0.2 [−2.7, +2.3] | 0.91 | +0.0 | 1.00 |
| on-policy KD seed 42 → seed 43 | −2.7 [−5.0, −0.4] | 0.031 | −2.4 | 0.050 |

### What we can claim

- **SFT on verified teacher chain-of-thought gives the gain**: 40.2 → 55.1% strict (mean of two
  seeds) and 48.1 → 55.2% lenient. The lenient gain (+7.1, p = 5e-7) shows it is not only the
  student learning the `####` format. It closes about 30% (strict) / 17% (lenient) of the gap to
  the teacher.
- **More distinct solutions per question help** (+3.0, p = 0.023), but SFT-4 also trains on
  about 4× more tokens, so diversity and training length are not separated.
- **Offline logit distillation adds nothing** on top of SFT (128 questions gained, 128 lost).
- **On-policy distillation is inconclusive**: +2.6 for one seed, −0.2 for the other; the two
  runs differ from each other as much as from SFT. We do not claim a gain from it.
- **The student only learns what the teacher can do**: on the 1176 test questions the teacher
  solves, the student goes 43.5 → 60.1% (SFT) → 61.7% (on-policy KD); on the 143 it gets wrong,
  it stays at 12.6 / 14.0 / 11.9%.

### Comparison with the Qwen2.5 report

The Qwen2.5 Technical Report ([arXiv:2412.15115](https://arxiv.org/abs/2412.15115)) gives these
GSM8K scores, with a protocol that differs from ours (4-shot for base models; not specified for
instruct models). They are for orientation only; all comparisons above use our own measurements.

| Model | Reported | Ours (strict / lenient) |
|---|---|---|
| Qwen2.5-0.5B (base) | 41.6 (Table 5, 4-shot) | not measured |
| Qwen2.5-0.5B-Instruct | 49.6 (Table 10) | 40.2 / 48.1 |
| Qwen2.5-7B (base) | 85.4 (Table 4, 4-shot) | not measured |
| Qwen2.5-7B-Instruct (our teacher) | 91.6 (Table 8) | 89.2 / 89.5 |

Our lenient score for the student is close to the reported one, so the harness is sound; the
strict gap is format (277 outputs without `####`, 104 of which end with the right number).

---

## Method

| Stage | What it does |
|---|---|
| 0. Teacher data (`kd/generate_data.py`) | Qwen2.5-7B-Instruct samples solutions (T = 0.8, top-p 0.95), adaptively: 8 per question, 8 more only if fewer than 4 distinct correct ones. Keep up to 4 distinct correct solutions ≤ 450 tokens; GSM8K reference solution when the teacher never succeeds. Result: 27,086 solutions for 6,973 questions (teacher solved 6,828). |
| 1. SFT (`kd/sft.py`) | Loss on solution tokens only, end-of-turn token supervised, prompt and answer tokenized separately. 3 epochs, lr 1e-5, batch 64. SFT-1 (1 solution / question) vs SFT-4 (all); SFT-4 chosen on dev. |
| 2. KD (`kd/distill.py`) | GKD-style, full vocabulary, teacher online in bf16. Offline: stored teacher text, forward KL. On-policy: student samples, teacher scores every token, reverse KL. 500 steps × 32 sequences, lr 5e-6, best dev checkpoint. |
| Evaluation (`kd/evaluate.py`, `kd/compare.py`) | One zero-shot prompt, greedy, 512 new tokens, strict and lenient parsing; Wilson CIs, paired bootstrap, exact McNemar. |

Data splits: 500 questions held out from GSM8K train as a dev set (seed 1234), used only for
model selection; 6,973 training questions; the 1319 test questions are used once per model.
The dev split is easier than test for every model (student: 54.4% dev vs 40.2% test), likely
because Qwen saw GSM8K train during pre-training, so dev scores are never reported as results.

### What changed from v1 (the original notebooks)

| Area | v1 | v2 |
|---|---|---|
| Baselines | Numbers copied from the Qwen report | Re-measured with the same harness |
| Model selection | Test set | 500-question dev split held out from train |
| Significance | None | Paired bootstrap CI + exact McNemar, two seeds |
| Answer parsing | Fell back to the last number | Strict (`####`) headline metric + lenient as a secondary metric |
| End of answer | `<|im_end|>` not trained → model repeated `#### n` | End-of-turn token supervised |
| Prompt/answer boundary | String concatenation merged `\n` + `\n` into one unseen token | Prompt and answer tokenized separately |
| Decoding | Qwen generation-config defaults (repetition penalty > 1) | Plain greedy / plain sampling |
| Teacher data | T = 0.2, 6 samples, keep the single shortest correct one | T = 0.8, adaptive 8+8 samples, up to 4 distinct correct ones, reference fallback |
| White-box KD | Offline top-10 logits with vocabulary mapping | Full-vocabulary KD (shared tokenizer), offline and on-policy |

---

## Repository layout

```
kd/common.py           prompt, answer parsing, data splits, tokenization with label masking
kd/generation.py       batched generation (vLLM if installed, else transformers)
kd/generate_data.py    Stage 0: sample and verify teacher solutions (adaptive, resumable)
kd/sft.py              Stage 1: SFT on teacher solutions
kd/losses.py           forward KL / reverse KL / generalized JSD over the full vocabulary
kd/distill.py          Stage 2: GKD-style distillation, --lambda_onpolicy in [0, 1]
kd/grpo.py             optional: GRPO with a verifiable reward (not run for the paper)
kd/evaluate.py         one evaluation protocol for every model; per-question predictions
kd/compare.py          accuracy CIs, paired bootstrap, McNemar
scripts/run_all.sh     the whole experiment on a GPU server (smoke / main / seeds / grpo)
tests/                 unit tests (python -m pytest -q tests)
experiments/gsm8k_v2/  results of the paper: summaries, per-question predictions, training logs
paper/                 LaTeX source, figures, analysis.py (recomputes every number in the paper)
run_pipeline_colab.ipynb, HUONG_DAN_COLAB.md   the same pipeline on Colab (guide in Vietnamese)
Knowledge_Distillation_LLM.ipynb, generate-cot-data.ipynb   v1 notebooks (historical)
```

## Reproducing

On a GPU server (the paper's runs used one 48 GB RTX PRO 5000 on Vast.ai, about 6.7 GPU-hours):

```bash
pip install -r requirements.txt vllm==0.11.0
python -m pytest -q tests
bash scripts/run_all.sh smoke      # ~10 min end-to-end check
bash scripts/run_all.sh main       # baselines -> teacher data -> SFT -> KD -> test eval -> maj@8
bash scripts/run_all.sh seeds 43   # SFT-4 + on-policy KD with a second seed
```

Run it inside `tmux`; every step skips itself when its output exists, so an interrupted run
resumes with the same command. Outputs go to `/workspace/kd_v2` (override with `WORK=...`).

Memory: with default settings the peak is about 39 GB (on-policy KD with the 7B teacher in bf16),
so a 48 GB GPU or an A100 80 GB runs everything unchanged. On a 40 GB GPU add
`--batch_size 4 --grad_accum 8` to the distillation runs (same effective batch). On 16–24 GB GPUs
use `--teacher_4bit` / `--load_in_4bit` and report it, since the teacher gets weaker. GPUs without
bf16 (T4, P100) fall back to fp16 with loss scaling. vLLM caps concurrent sequences at 256 on
GPUs under 70 GB; `scripts/run_all.sh` raises it to 1024 (`MAXSEQS`), which was 1.45× faster for
teacher sampling.

Rebuild the paper's numbers, figures and PDF from `experiments/gsm8k_v2`:

```bash
python paper/analysis.py
cd paper && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

Known harmless warning: transformers 4.57 prints "tokenizer ... with an incorrect regex pattern
... fix_mistral_regex" when loading a saved checkpoint; for these Qwen2.5 checkpoints the
tokenization was checked to be identical to the original tokenizer.

---

## Limitations

- SFT-1 vs SFT-4 confounds solution diversity with training length; offline vs on-policy KD
  confounds the text source with the divergence (FKL vs RKL).
- Two seeds, and only for SFT-4 and on-policy KD.
- The dev split is small (95% interval of about ±4 points for a single accuracy) and probably
  contaminated, so checkpoint selection is partly noise.
- One benchmark, final-answer accuracy only.
- maj@8 was measured for the on-policy KD model only.

## History

An earlier version of this README and paper (v1, top-K offline logit distillation) reported 52.2%
for the distilled student and compared it with the Qwen report's 41.6% (base) and 49.6%
(instruct), and gave 85.4% for the teacher. Those comparisons mixed protocols, the 85.4% is the
7B *base* model's score (the instruct teacher is reported at 91.6%), and the v1 checkpoint was not
kept, so the 52.2% cannot be re-measured with the v2 harness. v2 replaces those results.

## References

- Hinton et al., "Distilling the Knowledge in a Neural Network", 2015
- Kim and Rush, "Sequence-Level Knowledge Distillation", EMNLP 2016
- Gu et al., "MiniLLM: Knowledge Distillation of Large Language Models", ICLR 2024
- Agarwal et al., "On-Policy Distillation of Language Models: Learning from Self-Generated Mistakes", ICLR 2024
- Ho et al., "Large Language Models Are Reasoning Teachers", ACL 2023
- Wang et al., "Self-Consistency Improves Chain of Thought Reasoning in Language Models", ICLR 2023
- Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021
- Qwen Team, "Qwen2.5 Technical Report", 2025

## Author

Bui Hai Dang
Vietnam National University – University of Engineering and Technology
Institute for Artificial Intelligence
