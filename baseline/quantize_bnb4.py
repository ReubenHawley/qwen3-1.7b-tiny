import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

src = "Qwen/Qwen3-1.7B-Base"
out = "models/qwen3-1.7b-bnb4-nf4"

cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)
model = AutoModelForCausalLM.from_pretrained(src, quantization_config=cfg, device_map={"": 0})
tok = AutoTokenizer.from_pretrained(src)
model.save_pretrained(out)
tok.save_pretrained(out)
print("saved", out, f"{model.get_memory_footprint()/1e9:.2f} GB")
