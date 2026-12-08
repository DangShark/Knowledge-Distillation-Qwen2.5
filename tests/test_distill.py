import pytest
import torch

from kd.common import encode_example, render_prompt
from kd.distill import build_batch, selected_logits


@pytest.fixture(scope="module")
def model_and_tok():
    transformers = pytest.importorskip("transformers")
    name = "Qwen/Qwen2.5-0.5B-Instruct"
    try:
        tok = transformers.AutoTokenizer.from_pretrained(name)
        model = transformers.AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).eval()
    except Exception as e:
        pytest.skip(f"model unavailable: {e}")
    return model, tok


def test_build_batch_masks_only_completion():
    ids, att, lab = build_batch([[1, 2, 3], [4, 5]], [[7, 8], [9]], pad_id=0)
    assert ids.tolist() == [[1, 2, 3, 7, 8], [4, 5, 9, 0, 0]]
    assert att.tolist() == [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]
    assert lab.tolist() == [[-100, -100, -100, 7, 8], [-100, -100, 9, -100, -100]]


def test_selected_logits_matches_full_forward(model_and_tok):
    model, tok = model_and_tok
    qs = [("What is 2 + 3?", "2 + 3 = 5\n#### 5"), ("Double 21?", "21 * 2 = 42\n#### 42")]
    prompts, comps = [], []
    for q, s in qs:
        p = tok(render_prompt(tok, q), add_special_tokens=False)["input_ids"]
        e = encode_example(tok, q, s, 256)
        prompts.append(p)
        comps.append(e["input_ids"][len(p):])
    ids, att, lab = build_batch(prompts, comps, tok.pad_token_id)
    sel = lab[:, 1:] != -100
    with torch.no_grad():
        full = model(input_ids=ids, attention_mask=att).logits[:, :-1][sel]
        part = selected_logits(model, ids, att, sel)
    assert part.shape == full.shape == (sum(len(c) for c in comps), full.shape[-1])
    assert torch.allclose(part, full, atol=1e-4)
    # the selected positions predict exactly the completion tokens
    assert lab[:, 1:][sel].tolist() == comps[0] + comps[1]


def test_real_vocab_only_masks_padding_rows():
    from kd.generation import real_vocab_only

    class FakeTok:
        def __len__(self):
            return 5

    scores = torch.zeros(2, 8)
    scores[:, 6] = 100.0  # a padding row with the highest logit
    out = real_vocab_only(FakeTok())(torch.zeros(2, 1, dtype=torch.long), scores)
    assert torch.isinf(out[:, 5:]).all() and (out[:, 5:] < 0).all()
    assert out[:, :5].eq(0).all()
    assert out.softmax(-1).argmax(-1).lt(5).all()
