import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
m = "microsoft/phi-3-mini-4k-instruct"
bnbc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_use_double_quant=True,
                          bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained(m, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(m, quantization_config=bnbc,
                                             device_map="auto", torch_dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True, trust_remote_code=True)
# flash-attn 없이 SDPA/eager 사용
if hasattr(model.config, "attn_implementation"): model.config.attn_implementation = "sdpa"
print("Loaded 4-bit OK. dtype:", model.dtype)
