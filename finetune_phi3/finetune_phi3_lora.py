from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer, DataCollatorForLanguageModeling
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
import torch

# 모델 로드 (8bit + LoRA 세팅)
model_id = "microsoft/phi-2"  # 또는 phi-3-mini-4k-instruct 가능
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token  # 핵심 한 줄
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    load_in_8bit=True,
    trust_remote_code=True
)

# LoRA 설정
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.1,
    bias="none",
    task_type="CAUSAL_LM",
)

model = get_peft_model(model, peft_config)

# 데이터 로드
dataset = load_dataset("json", data_files="combined_dataset.jsonl")

# 전처리 함수
def preprocess(example):
    messages = example["messages"]
    prompt = ""
    for m in messages:
        role = m["role"]
        content = m["content"]
        if role == "user":
            prompt += f"<|user|>\n{content}\n"
        elif role == "assistant":
            prompt += f"<|assistant|>\n{content}\n"
    return tokenizer(prompt, truncation=True, padding="max_length", max_length=1024)

tokenized_dataset = dataset["train"].map(preprocess)

# 학습 설정
training_args = TrainingArguments(
    output_dir="./phi3_lora_output",
    per_device_train_batch_size=2,
    gradient_accumulation_steps=4,
    num_train_epochs=2,
    learning_rate=2e-4,
    logging_steps=5,
    save_strategy="no",
    report_to="none"
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()

# 완료 메시지
print("LoRA 파인튜닝 완료. 결과는 ./phi3_lora_output 에 저장됨.")