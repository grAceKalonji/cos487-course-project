"""Qwen3-4B text generation shared by Model 1 (question expansion) and Model 3 (paragraph expansion).

Settings follow the Qwen/Qwen3-4B model card for non-thinking mode: enable_thinking=False,
temperature 0.7, top-p 0.8, top-k 20 (the sampling settings the card recommends). A fixed seed is
set before every batch and every output is saved to a file, so runs are rebuilt from the saved
text and never depend on generating it again.
"""
import re

MODEL = "Qwen/Qwen3-4B"
SAMPLING = {"temperature": 0.7, "top_p": 0.8, "top_k": 20}
THINK = re.compile(r"<think>.*?</think>", re.S)


def clean_output(text):
    """Remove any empty <think></think> block and surrounding whitespace."""
    return THINK.sub("", text).strip()


class QwenGenerator:
    def __init__(self, model_name=MODEL, seed=42, max_new_tokens=160, dtype="bfloat16"):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from apps.llm.common import pick_device
        self.torch = torch
        self.device = pick_device()
        if self.device == "cpu":
            raise SystemExit("No GPU found. Run the LLM steps on the GPU server.")
        self.model_name = model_name
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.tok = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        self.model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=getattr(torch, dtype)).to(self.device)
        self.model.eval()

    def chat_prompt(self, user_text):
        return self.tok.apply_chat_template([{"role": "user", "content": user_text}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=False)

    def generate(self, user_texts):
        """List of user messages -> list of generated replies (same order)."""
        torch = self.torch
        torch.manual_seed(self.seed)
        if self.device == "cuda":
            torch.cuda.manual_seed_all(self.seed)
        batch = self.tok([self.chat_prompt(t) for t in user_texts], return_tensors="pt", padding=True).to(self.device)
        with torch.no_grad():
            out = self.model.generate(**batch, max_new_tokens=self.max_new_tokens, do_sample=True,
                                      pad_token_id=self.tok.pad_token_id, **SAMPLING)
        new_tokens = out[:, batch["input_ids"].shape[1]:]
        return [clean_output(t) for t in self.tok.batch_decode(new_tokens, skip_special_tokens=True)]

    def settings(self):
        return {"model": self.model_name, "seed": self.seed, "max_new_tokens": self.max_new_tokens,
                "enable_thinking": False, **SAMPLING}
