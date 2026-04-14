from transformers import AutoTokenizer, AutoModelForCausalLM, TrainingArguments, Trainer
from transformers import default_data_collator
from datasets import load_dataset
import torch

torch.cuda.empty_cache()

print("CUDA available:", torch.cuda.is_available())
print("CUDA device count:", torch.cuda.device_count())
print("Current device:", torch.cuda.current_device())
print("Device name:", torch.cuda.get_device_name(0))

# 사용자 정의 Trainer 클래스 생성
class CustomTrainer(Trainer):
    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        outputs = model(**inputs)
        logits = outputs.logits
        labels = inputs["input_ids"]

        # Shift for causal language modeling
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()

        loss_fct = torch.nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1)
        )
        return (loss, outputs) if return_outputs else loss

# 경로 설정
dataset_path = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"
model_id = "microsoft/phi-3-mini-4k-instruct"

# 모델 및 토크나이저 로드
tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    device_map="auto",
    torch_dtype=torch.float16,
    trust_remote_code=True,
    low_cpu_mem_usage=False
)

# 데이터셋 로드 및 전처리
dataset = load_dataset("json", data_files=dataset_path)

def tokenize(sample):
    messages = sample["messages"]
    prompt = ""
    for msg in messages:
        role = msg["role"]
        content = msg["content"]
        if role == "user":
            prompt += f"<|user|>{content}"
        elif role == "assistant":
            prompt += f"<|assistant|>{content}"
    return tokenizer(prompt, truncation=True, padding="max_length", max_length=1024)

tokenized_dataset = dataset["train"].map(tokenize)

# 학습 설정 
training_args = TrainingArguments(
    output_dir="./phi3_finetuned",
    per_device_train_batch_size=1,
    gradient_accumulation_steps=1,
    num_train_epochs=2,
    logging_steps=1,
    save_steps=10,
    save_total_limit=1,
    fp16=False,
    bf16=False,
    report_to="none"
) 

# 학습 실행
trainer = CustomTrainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset,
    data_collator=default_data_collator
)

trainer.train()
