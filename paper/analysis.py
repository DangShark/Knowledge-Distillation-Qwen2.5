"""Every number and figure in the paper, computed from experiments/gsm8k_v2.

  python paper/analysis.py

Writes paper/generated/numbers.tex (LaTeX macros used by main.tex, so no number in the
paper is typed by hand), paper/generated/numbers.json and paper/figures/*.pdf.
"""
from __future__ import annotations

import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from kd.compare import mcnemar_exact, paired_bootstrap, wilson  # noqa: E402

EXP = os.path.join(ROOT, "experiments", "gsm8k_v2")
OUT = os.path.join(ROOT, "paper", "generated")
FIG = os.path.join(ROOT, "paper", "figures")

# Qwen2.5 Technical Report (arXiv:2412.15115v2), GSM8K column.
REPORTED = {
    "base05": (41.6, "Table 5, base, 4-shot"),
    "instruct05": (49.6, "Table 10, instruct"),
    "base7": (85.4, "Table 4, base, 4-shot"),
    "instruct7": (91.6, "Table 8, instruct"),
}

RUNS = {  # macro prefix -> predictions file
    "instruct": "instruct_test_0shot",
    "instructfew": "instruct_test_4shot",
    "sftone": "sft_1sol_test_0shot",
    "sftfour": "sft_4sol_test_0shot",
    "sftfourB": "sft_4sol_s43_test_0shot",
    "kdoff": "kd_offline_test_0shot",
    "kdon": "kd_onpolicy_test_0shot",
    "kdonB": "kd_onpolicy_s43_test_0shot",
    "teacher": "teacher_test_0shot",
}

COMPARISONS = {  # macro prefix -> (baseline, new)
    "cInstSftone": ("instruct", "sftone"),
    "cInstSftfour": ("instruct", "sftfour"),
    "cInstSftfourB": ("instruct", "sftfourB"),
    "cInstKdon": ("instruct", "kdon"),
    "cInstKdonB": ("instruct", "kdonB"),
    "cSftoneSftfour": ("sftone", "sftfour"),
    "cSftfourKdoff": ("sftfour", "kdoff"),
    "cSftfourKdon": ("sftfour", "kdon"),
    "cSftfourBKdonB": ("sftfourB", "kdonB"),
    "cKdoffKdon": ("kdoff", "kdon"),
    "cSeedSft": ("sftfour", "sftfourB"),
    "cSeedKd": ("kdon", "kdonB"),
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load_preds(name):
    return {r["id"]: r for r in read_jsonl(os.path.join(EXP, "predictions", name + ".jsonl"))}


def load_summary(name):
    with open(os.path.join(EXP, "summaries", name + ".summary.json")) as f:
        return json.load(f)


def pct(x, nd=1):
    return f"{100 * x:.{nd}f}"


def signed(x, nd=1):
    return f"{100 * x:+.{nd}f}"


def pval(p):
    if p >= 0.01:
        return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"
    exp = math.floor(math.log10(p))
    mant = p / 10**exp
    return f"{mant:.1f}\\times10^{{{exp}}}"


def main():
    os.makedirs(OUT, exist_ok=True)
    os.makedirs(FIG, exist_ok=True)
    M = {}  # macro name -> value (string)
    J = {}

    preds = {k: load_preds(v) for k, v in RUNS.items()}
    ids = sorted(preds["instruct"])
    assert all(sorted(p) == ids for p in preds.values()), "runs must cover the same questions"
    n = len(ids)
    M["nTest"] = str(n)

    # per-run accuracy and output statistics
    for k, name in RUNS.items():
        s = load_summary(name)
        for metric, key in (("strict", "correct"), ("lenient", "correct_lenient")):
            c = sum(preds[k][i][key] for i in ids)
            lo, hi = wilson(c, n)
            tag = "S" if metric == "strict" else "L"
            M[f"{k}{tag}"] = pct(c / n)
            M[f"{k}{tag}lo"], M[f"{k}{tag}hi"] = pct(lo), pct(hi)
            J[f"{k}.{metric}"] = c / n
            J[f"{k}.{metric}.ci"] = (lo, hi)
        M[f"{k}NoAns"] = pct(s["no_answer_rate"])
        M[f"{k}HitMax"] = pct(s["hit_max_tokens_rate"])
        M[f"{k}Len"] = f"{s['avg_completion_tokens']:.0f}"

    # two-seed means
    for k, (a, b) in {"sftfourMean": ("sftfour", "sftfourB"), "kdonMean": ("kdon", "kdonB")}.items():
        for tag, metric in (("S", "strict"), ("L", "lenient")):
            v = (J[f"{a}.{metric}"] + J[f"{b}.{metric}"]) / 2
            M[f"{k}{tag}"] = pct(v)
            J[f"{k}.{metric}"] = v

    # paired comparisons
    for k, (a, b) in COMPARISONS.items():
        for tag, key in (("", "correct"), ("L", "correct_lenient")):
            base = [preds[a][i][key] for i in ids]
            new = [preds[b][i][key] for i in ids]
            lose = sum(1 for x, y in zip(base, new) if x and not y)
            win = sum(1 for x, y in zip(base, new) if y and not x)
            lo, hi = paired_bootstrap(base, new, 10000)
            diff = (sum(new) - sum(base)) / n
            p = mcnemar_exact(lose, win)
            M[f"{k}{tag}Diff"] = signed(diff)
            M[f"{k}{tag}Lo"], M[f"{k}{tag}Hi"] = signed(lo), signed(hi)
            M[f"{k}{tag}P"] = pval(p)
            M[f"{k}{tag}Win"], M[f"{k}{tag}Lose"] = str(win), str(lose)
            J[f"{k}{tag}"] = {"diff": diff, "ci": (lo, hi), "p": p, "win": win, "lose": lose}

    # gap to the teacher closed by SFT (two-seed mean)
    for tag, metric in (("S", "strict"), ("L", "lenient")):
        st, te, sf = J[f"instruct.{metric}"], J[f"teacher.{metric}"], J[f"sftfourMean.{metric}"]
        M[f"gapClosed{tag}"] = f"{100 * (sf - st) / (te - st):.0f}"

    # format effect of the off-the-shelf student
    inst = preds["instruct"]
    noans = [i for i in ids if inst[i]["preds"][0] is None]
    M["instructNoAnsCount"] = str(len(noans))
    M["instructNoAnsRight"] = str(sum(inst[i]["correct_lenient"] for i in noans))

    # accuracy split by whether the teacher solves the question
    tc = [i for i in ids if preds["teacher"][i]["correct"]]
    tw = [i for i in ids if not preds["teacher"][i]["correct"]]
    M["nTeacherRight"], M["nTeacherWrong"] = str(len(tc)), str(len(tw))
    split = {}
    for k in ("instruct", "sftfour", "sftfourB", "kdon", "kdonB", "kdoff", "sftone"):
        a = sum(preds[k][i]["correct"] for i in tc) / len(tc)
        b = sum(preds[k][i]["correct"] for i in tw) / len(tw)
        M[f"{k}OnTR"], M[f"{k}OnTW"] = pct(a), pct(b)
        split[k] = (a, b)
    for k, (a, b) in {"sftfourMean": ("sftfour", "sftfourB"), "kdonMean": ("kdon", "kdonB")}.items():
        M[f"{k}OnTR"] = pct((split[a][0] + split[b][0]) / 2)
        M[f"{k}OnTW"] = pct((split[a][1] + split[b][1]) / 2)
        split[k] = ((split[a][0] + split[b][0]) / 2, (split[a][1] + split[b][1]) / 2)

    # dev split (contamination check) and dev-based selection
    for k, name in {"instructDev": "instruct_dev_0shot", "sftoneDev": "sft_1sol_dev", "sftfourDev": "sft_4sol_dev"}.items():
        M[k] = pct(load_summary(name)["accuracy"])

    # sampling at test time
    m8 = load_summary("kd_onpolicy_test_maj8")
    M["majEight"], M["passEight"], M["sampleOne"] = pct(m8["maj@8"]), pct(m8["pass@8"]), pct(m8["sample@1"])

    # teacher data
    with open(os.path.join(EXP, "teacher_data_stats.json")) as f:
        td = json.load(f)
    M["tdQuestions"] = f"{td['questions']:,}"
    M["tdTeacher"] = f"{td['with_teacher_solution']:,}"
    M["tdGold"] = str(td["gold_fallback"])
    M["tdSolutions"] = f"{td['solutions']:,}"
    M["tdFour"] = f"{td['solutions_per_question']['4']:,}"
    M["tdSecond"] = str(td["samples_drawn"]["16"])
    M["tdSecondPct"] = pct(td["samples_drawn"]["16"] / td["questions"])
    M["tdPass"] = pct(td["mean_teacher_pass_rate"])
    M["tdPassOne"] = pct(td["share_pass_rate_1"])

    # distillation runs: dev curves and on-policy sample accuracy
    curves = {}
    for run in ("kd_offline", "kd_onpolicy", "kd_onpolicy_s43"):
        rows = read_jsonl(os.path.join(EXP, "train_logs", run + ".train_log.jsonl"))
        curves[run] = [(r["step"], r["dev_acc"]) for r in rows if "dev_acc" in r]
        if any("gen_acc" in r for r in rows):
            steps = [r for r in rows if "gen_acc" in r]
            first = sum(r["gen_acc"] for r in steps[:50]) / 50
            last = sum(r["gen_acc"] for r in steps[-50:]) / 50
            tag = "A" if run == "kd_onpolicy" else "B"
            M[f"genAccFirst{tag}"], M[f"genAccLast{tag}"] = pct(first), pct(last)
        M[f"minutes{run.replace('_', '').replace('s43', 'B')}"] = f"{rows[-1]['elapsed_min']:.0f}"
    allacc = [a for c in curves.values() for _, a in c]
    M["devCurveMin"], M["devCurveMax"] = pct(min(allacc)), pct(max(allacc))
    M["devNoise"] = pct(1.96 * math.sqrt(0.67 * 0.33 / 500))

    for k, (v, src) in REPORTED.items():
        M[f"rep{k.replace('05', 'Small').replace('7', 'Big')}"] = f"{v:.1f}"

    with open(os.path.join(OUT, "numbers.tex"), "w") as f:
        f.write("% generated by paper/analysis.py -- do not edit\n")
        for k in sorted(M):
            assert k.isalpha(), k
            f.write(f"\\newcommand{{\\{k}}}{{{M[k]}}}\n")
    with open(os.path.join(OUT, "numbers.json"), "w") as f:
        json.dump({"macros": M, "values": J}, f, indent=1, default=list)
    print(f"{len(M)} macros written")
    figures(J, split, curves, n)


def figures(J, split, curves, n):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 8.5, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2,
        "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
        "pdf.fonttype": 42,
    })

    # Figure 1: strict accuracy with 95% CI, lenient as a tick
    rows = [
        ("Qwen2.5-0.5B-Instruct", "instruct"),
        ("SFT, 1 solution / question", "sftone"),
        ("SFT, 4 solutions (seed 42)", "sftfour"),
        ("SFT, 4 solutions (seed 43)", "sftfourB"),
        ("SFT + offline KD (FKL)", "kdoff"),
        ("SFT + on-policy KD (seed 42)", "kdon"),
        ("SFT + on-policy KD (seed 43)", "kdonB"),
        ("Teacher: Qwen2.5-7B-Instruct", "teacher"),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 3.1))
    y = list(range(len(rows)))[::-1]
    for yi, (label, k) in zip(y, rows):
        s = 100 * J[f"{k}.strict"]
        lo, hi = (100 * v for v in J[f"{k}.strict.ci"])
        color = INK2 if k == "teacher" else BLUE
        ax.barh(yi, s, height=0.55, color=color, zorder=2)
        ax.plot([lo, hi], [yi, yi], color=INK, lw=0.9, zorder=3)
        lv = 100 * J[f"{k}.lenient"]
        ax.plot([lv, lv], [yi - 0.32, yi + 0.32], color=ORANGE, lw=2, zorder=4, solid_capstyle="butt")
        ax.text(max(hi, lv) + 1.2, yi, f"{s:.1f}", va="center", ha="left", color=INK, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"GSM8K test accuracy (%), n = {n}, 0-shot greedy")
    ax.xaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="y", length=0)
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=BLUE, label="strict (answer after ####), 95% CI"),
                       Line2D([0], [0], color=ORANGE, lw=2, label="lenient (last number)")],
              loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "accuracy.pdf"))
    plt.close(fig)

    # Figure 2: dev accuracy during distillation
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    styles = {"kd_offline": (ORANGE, "offline KD (FKL)"), "kd_onpolicy": (BLUE, "on-policy KD, seed 42"),
              "kd_onpolicy_s43": (AQUA, "on-policy KD, seed 43")}
    for run, (color, label) in styles.items():
        xs, ys = zip(*curves[run])
        ax.plot(xs, [100 * v for v in ys], color=color, lw=2, marker="o", ms=4, label=label,
                markeredgecolor="white", markeredgewidth=0.8)
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("dev accuracy (%), n = 500")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_ylim(62, 70)
    ax.legend(frameon=False, fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "dev_curves.pdf"))
    plt.close(fig)

    # Figure 3: accuracy on questions the teacher solves vs. does not
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    groups = [("Instruct", "instruct", BLUE), ("SFT (2 seeds)", "sftfourMean", ORANGE),
              ("SFT + on-policy KD (2 seeds)", "kdonMean", AQUA)]
    w = 0.26
    for j, (label, k, color) in enumerate(groups):
        vals = [100 * split[k][0], 100 * split[k][1]]
        xs = [x + (j - 1) * (w + 0.02) for x in (0, 1)]
        ax.bar(xs, vals, width=w, color=color, label=label, zorder=2)
        for x, v in zip(xs, vals):
            ax.text(x, v + 1, f"{v:.0f}", ha="center", va="bottom", fontsize=7, color=INK)
    tr, tw = J["teacher.strict"], 1 - J["teacher.strict"]
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"teacher correct\n(n = {round(tr * n)})", f"teacher wrong\n(n = {round(tw * n)})"])
    ax.set_ylabel("student accuracy (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.grid(True, color=GRID, lw=0.6, zorder=0)
    ax.tick_params(axis="x", length=0)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "teacher_split.pdf"))
    plt.close(fig)
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
