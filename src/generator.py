import time
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from src.config import DEVICE, DTYPE

TORCH_DTYPE = torch.float16 if DTYPE == "float16" else torch.float32


class InferenceScalingGenerator:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        if self.tokenizer.pad_token_id is None and self.tokenizer.eos_token_id is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            dtype=TORCH_DTYPE,
        ).to(DEVICE)
        self.model.eval()

    def _format_prompt(self, user_text: str):
        if hasattr(self.tokenizer, "chat_template") and self.tokenizer.chat_template:
            messages = [{"role": "user", "content": user_text}]
            return self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        return user_text

    def _encode_prompt(self, prompt_text: str):
        formatted = self._format_prompt(prompt_text)
        enc = self.tokenizer(formatted, return_tensors="pt").to(DEVICE)
        return formatted, enc

    def generate_once(
        self,
        prompt_text: str,
        max_new_tokens: int,
        do_sample: bool,
        temperature: float = 0.8,
        top_p: float = 0.95,
    ):
        formatted, enc = self._encode_prompt(prompt_text)
        input_len = enc["input_ids"].shape[-1]

        gen_kwargs = dict(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
            use_cache=True,
            return_dict_in_generate=True,
        )
        if do_sample:
            gen_kwargs["temperature"] = temperature
            gen_kwargs["top_p"] = top_p

        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(**gen_kwargs)
        if DEVICE == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()

        seq = out.sequences[0]
        completion_ids = seq[input_len:]
        completion_text = self.tokenizer.decode(completion_ids, skip_special_tokens=True)

        return {
            "formatted_prompt": formatted,
            "prompt_ids": enc["input_ids"][0].detach().cpu().tolist(),
            "completion_ids": completion_ids.detach().cpu().tolist(),
            "completion_text": completion_text,
            "generated_tokens": int(len(completion_ids)),
            "latency_ms": float((t1 - t0) * 1000.0),
        }

    def score_completion(self, prompt_text: str, completion_ids):
        """
        Mean logprob of generated completion tokens under the same model.
        Used as a cheap reranking proxy for best-of-N.
        """
        formatted, enc = self._encode_prompt(prompt_text)
        prompt_ids = enc["input_ids"][0].detach().cpu().tolist()
        full_ids = prompt_ids + completion_ids

        x = torch.tensor([full_ids], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            out = self.model(x, return_dict=True)

        logits = out.logits[0]
        prompt_len = len(prompt_ids)
        comp_len = len(completion_ids)

        pred_logits = logits[prompt_len - 1 : prompt_len - 1 + comp_len]
        gold = torch.tensor(completion_ids, dtype=torch.long, device=pred_logits.device)

        logprobs = torch.log_softmax(pred_logits, dim=-1)
        tok_logp = logprobs[torch.arange(comp_len, device=pred_logits.device), gold]

        return {
            "mean_logprob": float(tok_logp.mean().item()),
            "sum_logprob": float(tok_logp.sum().item()),
        }

    def cleanup(self):
        del self.model
        if DEVICE == "cuda":
            torch.cuda.empty_cache()
