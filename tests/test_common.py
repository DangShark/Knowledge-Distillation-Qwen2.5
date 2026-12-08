import pytest

from kd.common import (
    encode_example,
    end_of_turn_id,
    extract_answer,
    gold_solution_as_cot,
    is_correct,
    normalize_number,
    render_prompt,
    trim_after_answer,
)


@pytest.mark.parametrize(
    "raw,expected",
    [("1,234", "1234"), ("$18", "18"), ("-3.0", "-3"), ("0.50", "0.5"), ("72.", "72"), ("abc", None)],
)
def test_normalize_number(raw, expected):
    assert normalize_number(raw) == expected


def test_extract_answer_prefers_first_hash():
    assert extract_answer("9 * 2 = 18\n#### 18\n\n#### 20") == "18"
    assert extract_answer("so \\boxed{1,000}") == "1000"
    assert extract_answer("#### $1,250.00") == "1250"


def test_no_last_number_fallback():
    # A completion that never commits to an answer is wrong, even if a number matches.
    assert extract_answer("16 - 3 - 4 = 9, then 9 * 2 = 18") is None
    assert not is_correct("16 - 3 - 4 = 9, then 9 * 2 = 18", "18")


def test_trim_after_answer():
    assert trim_after_answer("a\n#### 5\nextra text") == "a\n#### 5"


def test_gold_solution_as_cot():
    ref = "Janet sells 16 - 3 - 4 = <<16-3-4=9>>9 duck eggs.\n#### 18"
    assert gold_solution_as_cot(ref) == "Janet sells 16 - 3 - 4 = 9 duck eggs.\n#### 18"


@pytest.fixture(scope="module")
def tok():
    transformers = pytest.importorskip("transformers")
    try:
        return transformers.AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    except Exception as e:  # offline without cache
        pytest.skip(f"tokenizer unavailable: {e}")


def test_encode_example_boundary_and_eos(tok):
    q, sol = "What is 2 + 3?", "2 + 3 = 5\n#### 5"
    enc = encode_example(tok, q, sol, max_len=512)
    prompt_ids = tok(render_prompt(tok, q), add_special_tokens=False)["input_ids"]
    # prompt tokens are exactly what inference sees (no merged '\n\n' at the boundary)
    assert enc["input_ids"][: len(prompt_ids)] == prompt_ids
    assert all(x == -100 for x in enc["labels"][: len(prompt_ids)])
    # the answer is supervised and ends with <|im_end|>
    assert enc["input_ids"][-1] == end_of_turn_id(tok) == tok.convert_tokens_to_ids("<|im_end|>")
    assert enc["labels"][-1] == end_of_turn_id(tok)
    assert tok.decode(enc["labels"][len(prompt_ids) : -1]) == sol


def test_encode_example_too_long(tok):
    assert encode_example(tok, "x " * 400, "#### 1", max_len=50) is None


def test_lenient_fallback_is_opt_in():
    text = "Profit = 250,000 - 180,000 = 70,000 dollars."
    assert extract_answer(text) is None
    assert extract_answer(text, lenient=True) == "70000"
    assert extract_answer("#### 5 then 7", lenient=True) == "5"
