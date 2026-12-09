"""Batched text generation with vLLM when installed (much faster), otherwise transformers."""
from __future__ import annotations

from typing import List, Optional

from .common import pick_dtype, stop_token_ids


def real_vocab_only(tokenizer):
    """LogitsProcessorList that forbids ids >= len(tokenizer).

    Qwen2.5 lm_heads have padding rows past the 151665 real tokens (0.5B: 151936 rows,
    7B: 152064). Plain sampling (top_k=0, top_p=1) can pick them; such an id is not a
    token, and fed to a model with a smaller embedding it crashes with an index error.
    """
    from transformers import LogitsProcessor, LogitsProcessorList

    n = len(tokenizer)

    class _RealVocabOnly(LogitsProcessor):
        def __call__(self, input_ids, scores):
            if scores.shape[-1] > n:
                scores[:, n:] = -float("inf")
            return scores

    return LogitsProcessorList([_RealVocabOnly()])


def has_vllm() -> bool:
    try:
        import vllm  # noqa: F401

        return True
    except Exception:
        return False


class Generator:
    """generate(prompts, n, temperature, top_p, max_new_tokens) -> List[List[dict]].

    Each inner list holds n samples for one prompt: {"text", "num_tokens", "finished"}.
    'finished' is False when the sample hit max_new_tokens without an end-of-turn token.
    """

    def __init__(
        self,
        model_path: str,
        backend: str = "auto",
        batch_size: int = 16,
        load_in_4bit: bool = False,
        gpu_memory_utilization: float = 0.85,
        max_model_len: int = 4096,
        seed: int = 0,
        max_num_seqs: Optional[int] = None,
    ):
        from transformers import AutoTokenizer

        self.backend = ("vllm" if has_vllm() else "hf") if backend == "auto" else backend
        self.tok = AutoTokenizer.from_pretrained(model_path)
        self.stop_ids = stop_token_ids(self.tok)
        self.batch_size = batch_size
        if self.backend == "vllm":
            from vllm import LLM

            kw = {}
            if load_in_4bit:
                kw["quantization"] = "bitsandbytes"
            # vLLM caps concurrent sequences at 256 on GPUs under 70 GB (1024 above). For
            # 16 samples x 512 questions that leaves most of the KV cache unused.
            if max_num_seqs:
                kw["max_num_seqs"] = max_num_seqs
            self.llm = LLM(
                model=model_path,
                dtype="bfloat16" if str(pick_dtype()).endswith("bfloat16") else "float16",
                gpu_memory_utilization=gpu_memory_utilization,
                max_model_len=max_model_len,
                seed=seed,
                **kw,
            )
        else:
            import torch
            from transformers import AutoModelForCausalLM, BitsAndBytesConfig

            kw = {"dtype": pick_dtype()}
            if load_in_4bit:
                kw["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_compute_dtype=pick_dtype(),
                )
            if torch.cuda.is_available():
                kw["device_map"] = "auto"
            self.model = AutoModelForCausalLM.from_pretrained(model_path, **kw).eval()
            self.tok.padding_side = "left"
            if self.tok.pad_token_id is None:
                self.tok.pad_token = self.tok.eos_token

    def generate(
        self,
        prompts: List[str],
        n: int = 1,
        temperature: float = 0.0,
        top_p: float = 1.0,
        max_new_tokens: int = 512,
    ) -> List[List[dict]]:
        if self.backend == "vllm":
            return self._generate_vllm(prompts, n, temperature, top_p, max_new_tokens)
        return self._generate_hf(prompts, n, temperature, top_p, max_new_tokens)

    def _generate_vllm(self, prompts, n, temperature, top_p, max_new_tokens):
        from vllm import SamplingParams

        sp = SamplingParams(
            n=n,
            temperature=temperature,
            top_p=top_p if temperature > 0 else 1.0,
            max_tokens=max_new_tokens,
            stop_token_ids=self.stop_ids,
            repetition_penalty=1.0,
        )
        outs = self.llm.generate(prompts, sp, use_tqdm=True)
        res = []
        for o in outs:
            res.append(
                [
                    {
                        "text": c.text,
                        "num_tokens": len(c.token_ids),
                        "finished": c.finish_reason == "stop",
                    }
                    for c in o.outputs
                ]
            )
        return res

    def _generate_hf(self, prompts, n, temperature, top_p, max_new_tokens):
        import torch
        from tqdm.auto import tqdm

        # Sort by length so each batch has little padding; restore order at the end.
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
        results: List[Optional[List[dict]]] = [None] * len(prompts)
        per_batch = max(1, self.batch_size // max(1, n))
        device = next(self.model.parameters()).device
        for start in tqdm(range(0, len(order), per_batch), desc="generate"):
            idx = order[start : start + per_batch]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to(device)
            gen_kw = dict(
                max_new_tokens=max_new_tokens,
                eos_token_id=self.stop_ids,
                pad_token_id=self.tok.pad_token_id,
                num_return_sequences=n,
                # Qwen's generation_config sets repetition_penalty=1.1, top_k=20, top_p=0.8;
                # override them so greedy is greedy and sampling is plain sampling.
                repetition_penalty=1.0,
                logits_processor=real_vocab_only(self.tok),
            )
            if temperature > 0:
                gen_kw.update(do_sample=True, temperature=temperature, top_p=top_p, top_k=0)
            else:
                gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
            with torch.inference_mode():
                out = self.model.generate(**enc, **gen_kw)
            new = out[:, enc["input_ids"].shape[1] :]
            for j, i in enumerate(idx):
                samples = []
                for k in range(n):
                    ids = new[j * n + k].tolist()
                    finished = False
                    cut = len(ids)
                    for p, t in enumerate(ids):
                        if t in self.stop_ids:
                            cut, finished = p, True
                            break
                    ids = ids[:cut]
                    samples.append(
                        {
                            "text": self.tok.decode(ids, skip_special_tokens=True),
                            "num_tokens": len(ids),
                            "finished": finished,
                        }
                    )
                results[i] = samples
        return results  # type: ignore[return-value]
