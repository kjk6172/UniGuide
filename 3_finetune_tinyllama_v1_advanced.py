from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset, Dataset
import torch
import json

# 1. Load and parse the JSONL file manually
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

# 2. Paths and model
dataset_path = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"
model_id = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

# 3. Load dataset
dataset = load_jsonl(dataset_path)

# 4. Load tokenizer and model
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.float16,  # VRAM 절약을 위해 float16 사용
    low_cpu_mem_usage=True,      # CPU 메모리 사용량을 줄이기 위해 low_cpu_mem_usage 설정
    device_map="cuda",  # GPU 사용
    trust_remote_code=True
)

# 5. Tokenization
def tokenize(example):
    output = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=256,  # VRAM 절약을 위해 최대 길이를 256으로 설정
    )
    output["labels"] = output["input_ids"].copy()
    return output

tokenized_dataset = dataset.map(tokenize, batched=True, remove_columns=["text"])

# 6. TrainingArguments
training_args = TrainingArguments(
    output_dir="C:/PennGPT/finetuned_complete",
    per_device_train_batch_size=1,  # VRAM이 부족할 수 있으므로 배치 사이즈를 1로 설정
    num_train_epochs=3,
    learning_rate=5e-6,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",          # 각 epoch마다 저장
    save_total_limit=1,             # 가장 마지막 체크포인트 하나만 유지
    report_to="none",
    fp16=True,
    fp16_full_eval=False,  # FP16 평가를 위해 설정
    gradient_checkpointing=True,  # VRAM 절약을 위해 gradient checkpointing 사용
    gradient_accumulation_steps=1,
    max_grad_norm=1.0,  # 그래디언트 클리핑
    optim="adamw_torch",  # AdamW 옵티마이저 사용
    remove_unused_columns=False
)


# 7. DataCollator
data_collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False)

# 8. Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
    data_collator=data_collator,
)

# 9. Train
trainer.train()
