import random

from kd.generate_data import distinct_correct, select_solutions


def s(text, finished=True, num_tokens=50):
    return {"text": text, "finished": finished, "num_tokens": num_tokens}


SAMPLES = [
    s("2 + 3 = 5\n#### 5"),
    s("2 + 3 = 5\n####   5"),            # same text up to whitespace: duplicate
    s("3 + 2 = 5\n#### 5\nextra text"),  # trimmed after the answer line
    s("2 + 3 = 6\n#### 6"),              # wrong
    s("2 + 3 = 5\n#### 5 again", finished=False),  # hit max tokens
    s("long way\n#### 5", num_tokens=999),          # too long
    s("no final answer 5"),               # no ####
]


def test_distinct_correct_filters_and_dedupes():
    got = distinct_correct(SAMPLES, "5", max_tokens=450)
    assert got == ["2 + 3 = 5\n#### 5", "3 + 2 = 5\n#### 5"]


def test_select_solutions_is_random_subset_of_distinct_correct():
    pool = set(distinct_correct(SAMPLES, "5", 450))
    for seed in range(5):
        got = select_solutions(SAMPLES, "5", keep=1, max_tokens=450, rng=random.Random(seed))
        assert len(got) == 1 and got[0] in pool
    assert sorted(select_solutions(SAMPLES, "5", 4, 450, random.Random(0))) == sorted(pool)
