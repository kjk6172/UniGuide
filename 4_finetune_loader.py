from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# 1. 저장된 체크포인트 경로
checkpoint_path = "C:/PennGPT/finetuned_phi3_fast/checkpoint-442"

# 2. tokenizer와 model 로드
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(checkpoint_path, trust_remote_code=True).to("cuda")

# 3. 프롬프트 입력
prompt = "Q: Which majors are in Penn State IST?\nA:"

# 4. 토크나이즈
inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

# 5. 모델 추론
with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=1000,
        do_sample=True,
        temperature=0.7,
        top_p=0.95
    )

# 6. 결과 디코딩
response = tokenizer.decode(outputs[0], skip_special_tokens=True)
print(response)
