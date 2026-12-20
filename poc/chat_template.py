"""SmolLM2-Instruct chat template (ChatML), matching tokenizer_config.json."""

DEFAULT_SYSTEM = "You are a helpful AI assistant named SmolLM, trained by Hugging Face"
IM_END = "<|im_end|>"


def render(messages, add_generation_prompt=True, system=DEFAULT_SYSTEM, think=True):
    """system=None: no default system prompt (Qwen3). think=False: Qwen3's
    enable_thinking=False -- an empty think block opens the answer."""
    if system is not None and (not messages or messages[0]["role"] != "system"):
        messages = [{"role": "system", "content": system}] + list(messages)
    text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
    if add_generation_prompt:
        text += "<|im_start|>assistant\n" + ("" if think else "<think>\n\n</think>\n\n")
    return text
