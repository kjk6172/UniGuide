from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
)
from peft import prepare_model_for_kbit_training, get_peft_model, LoraConfig, TaskType
from datasets import load_dataset, Dataset
import json
import torch

# 1. 경로 설정
model_id = "microsoft/phi-3-mini-4k-instruct"
dataset_path = dataset_path = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"

# 2. tokenizer 로드
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

# 3. 모델 로딩 (8bit quantization)
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",          # 또는 "fp4"
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.bfloat16  # RTX 40 계열이면 bfloat16 권장
)

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    quantization_config=bnb_config,
    trust_remote_code=True,
    attn_implementation="eager",  # flash-attn 없을 때 안전
)

model = prepare_model_for_kbit_training(model)

# 4. LoRA 설정
lora_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
)

model = get_peft_model(model, lora_config)

# 5. JSONL 데이터 로드 함수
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
                    if role == "user":
                        text += f"User: {content.strip()}\n"
                    elif role == "assistant":
                        text += f"Assistant: {content.strip()}\n"
                text += "Assistant:"  # 답변 유도
                data.append({"text": text})
    return Dataset.from_list(data)

raw_dataset = load_jsonl(dataset_path)

# 6. Tokenization
def tokenize(example):
    tokens = tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=512,  # VRAM 6~8GB 이하 유지
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

tokenized_dataset = raw_dataset.map(tokenize, batched=True, remove_columns=["text"])

# 7. 학습 설정
training_args = TrainingArguments(
    output_dir="C:/PennGPT/finetuned_complete_phi3",
    per_device_train_batch_size=1,
    num_train_epochs=3,
    learning_rate=2e-5,
    logging_dir="./logs",
    logging_steps=10,
    save_strategy="epoch",
    save_total_limit=2,
    report_to="none",
    bf16=False,
    fp16=False,  # 8bit일 땐 꺼야 안전
    gradient_checkpointing=True,
)

# 8. Trainer 구성
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    tokenizer=tokenizer,
)

print("is_loaded_in_4bit:", getattr(model, "is_loaded_in_4bit", False))

# 9. 학습 시작
trainer.train()
