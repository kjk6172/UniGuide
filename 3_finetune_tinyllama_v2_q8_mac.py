from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
)
from peft import get_peft_model, LoraConfig, TaskType
from datasets import load_dataset
import json
import torch
import os

# 0. 디바이스 설정 (Mac용 MPS)
device = "mps" if torch.backends.mps.is_available() else "cpu"
print(f"✅ Using device: {device}")

# 1. 경로 설정
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
dataset_path = "/Users/kim/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"
output_dir = "/Users/kim/PennGPT/finetuned_complete_mac"

# 2. 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 3. 모델 로드 (8bit quantization 제거)
model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True)
model.to(device)  # 수동 MPS 디바이스 설정

# 4. LoRA 설정
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)

# 5. 데이터셋 로드
from datasets import Dataset

def load_jsonl(path):
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            entry = json.loads(line)
            if "messages" in entry:
                messages = entry["messages"]
                text = ""
                for msg in messages:
                    role = msg["role"]
                    content = msg["content"]
                    if role == "system":
                        text += f"<|system|>\n{content}\n"
                    elif role == "user":
                        text += f"<|user|>\n{content}\n"
                    elif role == "assistant":
                        text += f"<|assistant|>\n{content}\n"
                data.append({"text": text})
    return Dataset.from_list(data)

raw_dataset = load_jsonl(dataset_path)

# 6. 전처리
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256,
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = raw_dataset.map(tokenize, batched=True, remove_columns=["text"])

# 7. 학습 설정
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    num_train_epochs=3,
    learning_rate=2e-5,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    bf16=False,
    fp16=False,
    gradient_checkpointing=False,  # MPS에서 오류 유발 가능
)

# 8. Trainer 구성 및 학습
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=default_data_collator,
)

trainer.train()
