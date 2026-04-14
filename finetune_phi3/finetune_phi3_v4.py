from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from datasets import load_dataset
import torch
import os

# GPU 메모리 초기화
torch.cuda.empty_cache()

# CUDA 정보 출력
print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
print("Current device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(torch.cuda.current_device()))

# 경로 설정
dataset_path = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"
model_id = "microsoft/phi-3-mini-4k-instruct"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    trust_remote_code=True,
    low_cpu_mem_usage=True
)
model = model.half()  # float16 수동 변환
model.to("cuda")

print("모델이 위치한 디바이스:", next(model.parameters()).device)

# 데이터셋 로드 및 전처리
dataset = load_dataset("json", data_files=dataset_path)

def tokenize(sample):
    messages = sample["messages"]
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        prompt += f"{role} says {content.strip()} "

    prompt += "assistant says"  # 학습 종료 지점 (option)
    tokens = tokenizer(prompt, truncation=True, padding="max_length", max_length=256)
    tokens["labels"] = tokens["input_ids"].copy()

    # 디버깅
    print("\n[Prompt 확인]", prompt)
    print("[input_ids 앞 20개]", tokens["input_ids"][:20])
    print("[UNK 개수]", tokens["input_ids"].count(32000), "/", len(tokens["input_ids"]))
    return tokens

tokenized_dataset = dataset["train"].map(tokenize)

# 첫 샘플 확인
print("토큰화된 첫 샘플:", tokenized_dataset[0])

# 학습 설정
training_args = TrainingArguments(
    output_dir="C:/PennGPT/finetuned_complete",
    per_device_train_batch_size=1,
    num_train_epochs=2,
    learning_rate=5e-5,
    logging_dir="./logs",
    logging_steps=1,
    fp16=False,
    bf16=False,
    gradient_checkpointing=True,
    gradient_accumulation_steps=1,
    max_grad_norm=0.3,
    report_to="none",
)

# Trainer 구성
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=default_data_collator,
)

# 학습 시작
trainer.train()
