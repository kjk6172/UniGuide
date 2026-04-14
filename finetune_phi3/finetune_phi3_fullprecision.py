from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from datasets import load_dataset
from torch.utils.data import DataLoader
from transformers import default_data_collator
import torch
import os

torch.cuda.empty_cache()

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
print("Current device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(0))

# 1. 경로 설정
dataset_path = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"
model_id = "microsoft/phi-3-mini-4k-instruct"

# 2. 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",  # 자동으로 GPU에 올리도록
    torch_dtype=torch.float32,  # fp16 고정
    trust_remote_code=True,
    low_cpu_mem_usage=False,  # GPU 사용 최대화
)

# 3. 데이터셋 로드 및 토크나이즈
dataset = load_dataset("json", data_files=dataset_path)

def tokenize(sample):
    prompt = ""
    for msg in sample["messages"]:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
    return tokenizer(prompt, truncation=True, padding="max_length", max_length=1024)

tokenized_dataset = dataset["train"].map(tokenize, batched=False)

# 4. 학습 설정
training_args = TrainingArguments(
    output_dir="C:/PennGPT/finetuned_complete",
    num_train_epochs=2,
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,  # GPU 메모리 최적화
    logging_steps=1,
    save_steps=20,
    save_total_limit=2,
    learning_rate=2e-5,
    fp16=True,
    bf16=False,
    optim="adamw_torch",
    report_to="none"
)

# 5. Trainer 구성 및 학습 시작
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=default_data_collator,
)

trainer.train()
