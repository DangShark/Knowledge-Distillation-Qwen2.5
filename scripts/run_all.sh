#!/usr/bin/env bash
# Run the KD v2 pipeline on a GPU server (same steps as run_pipeline_colab.ipynb).
#
#   bash scripts/run_all.sh smoke      # tiny end-to-end check (~10 min)
#   bash scripts/run_all.sh main       # baselines -> data -> SFT -> KD -> test eval -> maj@8
#   bash scripts/run_all.sh grpo       # optional: GRPO on top of on-policy KD
#   bash scripts/run_all.sh seeds 43   # optional: SFT + on-policy KD again with another seed
#
# Every step skips itself when its output exists, so after an interruption just run
# the same command again. Run inside tmux so a dropped SSH session does not kill it.
# Override locations/models with env vars: WORK, SCRATCH, TEACHER, STUDENT, BACKEND.
set -euo pipefail

WORK=${WORK:-/workspace/kd_v2}
SCRATCH=${SCRATCH:-/workspace/tmp}
TEACHER=${TEACHER:-Qwen/Qwen2.5-7B-Instruct}
STUDENT=${STUDENT:-Qwen/Qwen2.5-0.5B-Instruct}
# vLLM concurrent sequences. Its default is 256 on GPUs < 70 GB and on any A100, which
# leaves most of the KV cache idle when sampling 16 solutions per question.
MAXSEQS=${MAXSEQS:-1024}
# Fewer OOMs from fragmentation (the first SFT OOM had 8 GB reserved but unallocated).
export PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
D=$WORK/data; C=$WORK/ckpt; R=$WORK/results; L=$WORK/logs
DATA=$D/teacher7b.jsonl
mkdir -p "$D" "$C" "$R" "$L" "$SCRATCH"
cd "$(dirname "$0")/.."

if [ -z "${BACKEND:-}" ]; then
  if python -c "import vllm" 2>/dev/null; then BACKEND=vllm; else BACKEND=hf; fi
fi
echo "backend=$BACKEND work=$WORK teacher=$TEACHER student=$STUDENT"

# run <log-name> <command...>: echo, run, append output to $L/<log-name>.log; abort on error
run() {
  local log=$L/$1.log; shift
  echo ">> $*" | tee -a "$log"
  "$@" 2>&1 | tee -a "$log"
}
have() { if [ -e "$1" ]; then echo "skip (exists): $1"; return 0; fi; return 1; }
acc() { python -c "import json,sys; print(json.load(open(sys.argv[1]))['accuracy'])" "$1.summary.json"; }

stage_smoke() {
  local S=$SCRATCH/smoke
  rm -rf "$S"
  run smoke python -m pytest -q tests
  run smoke python -m kd.generate_data --teacher "$TEACHER" --out "$S/data.jsonl" --limit 16 --num_samples 4 --fallback_gold --backend "$BACKEND"
  run smoke python -m kd.sft --data "$S/data.jsonl" --out "$S/sft" --trainer_dir "$S/tmp" --max_steps 5 --batch_size 4 --grad_accum 1
  run smoke python -m kd.distill --student "$S/sft" --teacher "$TEACHER" --data "$S/data.jsonl" --out "$S/kd" --max_steps 2 --batch_size 4 --grad_accum 2 --eval_every 2 --eval_limit 32
  run smoke python -m kd.evaluate --model "$S/kd/best" --split dev --limit 32 --backend "$BACKEND" --out "$S/eval"
  run smoke python -m kd.compare "$S/eval.jsonl" "$S/eval.jsonl" --iters 200
  touch "$WORK/SMOKE_OK"
  echo "SMOKE TEST OK"
}

evaluate() {  # evaluate <log> <model> <split> <n_shot> <name> [extra args]
  local log=$1 model=$2 split=$3 shot=$4 name=$5; shift 5
  have "$R/$name.summary.json" || run "$log" python -m kd.evaluate --model "$model" --split "$split" --n_shot "$shot" --backend "$BACKEND" --max_num_seqs "$MAXSEQS" --out "$R/$name" "$@"
}

stage_baselines() {
  evaluate baselines "$STUDENT" test 0 instruct_test_0shot
  evaluate baselines "$STUDENT" test 4 instruct_test_4shot
  evaluate baselines "$STUDENT" dev  0 instruct_dev_0shot
  evaluate baselines "$TEACHER" test 0 teacher_test_0shot
}

stage_data() {  # resumable by itself
  run generate_data python -m kd.generate_data --teacher "$TEACHER" --out "$DATA" --fallback_gold --backend "$BACKEND" --max_num_seqs "$MAXSEQS"
}

stage_sft() {
  have "$C/sft_1sol/config.json" || run sft_1sol python -m kd.sft --data "$DATA" --out "$C/sft_1sol" --trainer_dir "$SCRATCH/trainer/sft_1sol" --max_per_question 1
  have "$C/sft_4sol/config.json" || run sft_4sol python -m kd.sft --data "$DATA" --out "$C/sft_4sol" --trainer_dir "$SCRATCH/trainer/sft_4sol"
  evaluate sft_1sol "$C/sft_1sol" dev 0 sft_1sol_dev
  evaluate sft_4sol "$C/sft_4sol" dev 0 sft_4sol_dev
}

sft_best() {  # rule fixed in advance: the SFT run with the higher dev accuracy
  python - "$R" <<'EOF'
import json, sys
r = sys.argv[1]
dev = {n: json.load(open(f"{r}/{n}_dev.summary.json"))["accuracy"] for n in ("sft_1sol", "sft_4sol")}
print(max(dev, key=dev.get))
EOF
}

stage_kd() {
  local best; best=$(sft_best)
  echo "SFT chosen on dev: $best" | tee -a "$L/kd.log"
  have "$C/kd_offline/last/config.json" || { rm -rf "$C/kd_offline"; run kd_offline python -m kd.distill --student "$C/$best" --teacher "$TEACHER" --data "$DATA" --out "$C/kd_offline" --lambda_onpolicy 0 --divergence fkl; }
  have "$C/kd_onpolicy/last/config.json" || { rm -rf "$C/kd_onpolicy"; run kd_onpolicy python -m kd.distill --student "$C/$best" --teacher "$TEACHER" --data "$DATA" --out "$C/kd_onpolicy" --lambda_onpolicy 1 --divergence rkl; }
}

stage_test() {
  evaluate final_eval "$C/sft_1sol"         test 0 sft_1sol_test_0shot
  evaluate final_eval "$C/sft_4sol"         test 0 sft_4sol_test_0shot
  evaluate final_eval "$C/kd_offline/best"  test 0 kd_offline_test_0shot
  evaluate final_eval "$C/kd_onpolicy/best" test 0 kd_onpolicy_test_0shot

  local best; best=$(sft_best)
  local out=$R/RESULTS.md
  : > "$out"
  local names="instruct sft_1sol sft_4sol kd_offline kd_onpolicy" files=""
  for n in $names; do files="$files $R/${n}_test_0shot.jsonl"; done
  for metric in strict lenient; do
    # shellcheck disable=SC2086
    run compare python -m kd.compare $files --names $names --metric "$metric" | tee -a "$out"
  done
  for pair in "instruct sft_1sol" "sft_1sol sft_4sol" "$best kd_offline" "$best kd_onpolicy" "kd_offline kd_onpolicy"; do
    set -- $pair
    run compare python -m kd.compare "$R/$1_test_0shot.jsonl" "$R/$2_test_0shot.jsonl" --names "$1" "$2" | tee -a "$out"
  done
  run compare python -m kd.compare "$R/instruct_test_4shot.jsonl" "$R/kd_onpolicy_test_0shot.jsonl" --names instruct_4shot kd_onpolicy | tee -a "$out"
  echo "tables written to $out"
}

stage_maj8() {
  evaluate maj8 "$C/kd_onpolicy/best" test 0 kd_onpolicy_test_maj8 --num_samples 8 --temperature 0.7
}

stage_grpo() {
  have "$C/grpo/config.json" || run grpo python -m kd.grpo --model "$C/kd_onpolicy/best" --out "$C/grpo" --trainer_dir "$SCRATCH/trainer/grpo" --use_vllm
  evaluate grpo "$C/grpo" test 0 grpo_test_0shot
  run compare python -m kd.compare "$R/kd_onpolicy_test_0shot.jsonl" "$R/grpo_test_0shot.jsonl" --names kd_onpolicy grpo | tee -a "$R/RESULTS.md"
}

stage_seeds() {
  local seed=${1:?usage: run_all.sh seeds <seed>} best; best=$(sft_best)
  local extra=""; [ "$best" = sft_1sol ] && extra="--max_per_question 1"
  local sft=${best}_s$seed kd=kd_onpolicy_s$seed
  # shellcheck disable=SC2086
  have "$C/$sft/config.json" || run "$sft" python -m kd.sft --data "$DATA" --out "$C/$sft" --trainer_dir "$SCRATCH/trainer/$sft" --seed "$seed" $extra
  have "$C/$kd/last/config.json" || { rm -rf "$C/$kd"; run "$kd" python -m kd.distill --student "$C/$sft" --teacher "$TEACHER" --data "$DATA" --out "$C/$kd" --seed "$seed" --lambda_onpolicy 1 --divergence rkl; }
  evaluate seeds "$C/$sft" test 0 "${sft}_test_0shot"
  evaluate seeds "$C/$kd/best" test 0 "${kd}_test_0shot"
  run compare python -m kd.compare "$R/instruct_test_0shot.jsonl" "$R/${sft}_test_0shot.jsonl" "$R/${kd}_test_0shot.jsonl" | tee -a "$R/RESULTS.md"
}

summary() {
  python - "$R" <<'EOF'
import glob, json, os, sys
for f in sorted(glob.glob(f"{sys.argv[1]}/*.summary.json")):
    s = json.load(open(f))
    print(f"{os.path.basename(f)[:-13]:32s} n={s['n']:4d} strict={s['accuracy']:.3f} lenient={s['accuracy_lenient']:.3f} "
          f"no_ans={s['no_answer_rate']:.3f} hit_max={s['hit_max_tokens_rate']:.3f} len={s['avg_completion_tokens']:.0f}")
EOF
}

case "${1:-}" in
  smoke) stage_smoke ;;
  main)
    [ -e "$WORK/SMOKE_OK" ] || { echo "run 'smoke' first"; exit 1; }
    stage_baselines; stage_data; stage_sft; stage_kd; stage_test; stage_maj8; summary
    echo "MAIN PIPELINE DONE" ;;
  grpo) stage_grpo; summary ;;
  seeds) stage_seeds "${2:-}"; summary ;;
  summary) summary ;;
  *) sed -n '2,12p' "$0"; exit 1 ;;
esac
