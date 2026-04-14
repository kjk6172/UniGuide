# 3_finetune_phi3_v5_fast.py
# RTX 4080 / Windows / QLoRA 4-bit / TRL SFTTrainer (packing) / Phi-3-mini-4k-instruct

import os, json, random
from typing import List, Dict

import torch
from datasets import Dataset
from transformers import (
    AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
)
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig

# =========================
# 0) 경로/하이퍼파라미터
# =========================
MODEL_ID     = "microsoft/phi-3-mini-4k-instruct"
DATASET_JSONL = r"C:\PennGPT\combined_jsonl_finetune\combined_dataset.jsonl"   # <-- 네 JSONL 경로
OUT_DIR       = r"C:\PennGPT\finetuned_phi3_fast"

SEED = 42
MAX_SEQ_LEN = 512           # 속도/효율 우선. 품질 더 원하면 1024~2048로 점증
EPOCHS = 1                  # 우선 1 epoch. 필요 시 SFTConfig(max_steps=...)로 전환
LR = 2e-5
BSZ = 32                    # 4-bit + 4080이면 32도 여유. 모자라면 16으로
GRAD_ACCUM = 1
SAVE_STEPS = 1000
LOG_STEPS  = 50
VAL_SPLIT  = 0.1            # 10% 검증 분리(early stop 쓰려면 콜백 추가)

# =========================
# 1) 재현성/폴더 준비
# =========================
os.makedirs(OUT_DIR, exist_ok=True)
random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

# =========================
# 2) 토크나이저
# =========================
tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
tokenizer.padding_side = "right"
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# =========================
# 3) 4-bit 로드 (QLoRA 준비)
# =========================
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True,
    trust_remote_code=True,
)
model.config.use_cache = False
if hasattr(model.config, "attn_implementation"):
    model.config.attn_implementation = "sdpa"  # flash-attn 없이 안전

# 4) LoRA 적용 (필요 모듈 위주)
lora_cfg = LoraConfig(
    r=8,
    lora_alpha=16,
    lora_dropout=0.05,
    bias="none",
    task_type=TaskType.CAUSAL_LM,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],  # Phi-3 호환
)
model = prepare_model_for_kbit_training(model)
model = get_peft_model(model, lora_cfg)

# 4-bit 모델은 torch.compile 금지 (자동 가드)
if not getattr(model, "is_loaded_in_4bit", False):
    try:
        model = torch.compile(model, mode="reduce-overhead", fullgraph=False)
    except Exception:
        pass

# =========================
# 5) 데이터 로딩/전처리
#    - messages 포맷 or (instruction/input/output) or (question/answer)
#    - TRL SFTTrainer에서는 문자열 필드("text")가 있으면 packing=True 사용 시 가장 안전
# =========================
def to_messages(obj: Dict) -> List[Dict]:
    """
    다양한 JSONL 스키마를 통일하여 messages 배열 반환
    """
    if "messages" in obj and isinstance(obj["messages"], list):
        # 이미 chat 포맷
        msgs = []
        for m in obj["messages"]:
            role = m.get("role", "").strip().lower()
            content = (m.get("content", "") or "").strip()
            if not content:
                continue
            if role not in {"system", "user", "assistant"}:
                role = "user" if role == "human" else "assistant"
            msgs.append({"role": role, "content": content})
        return msgs

    # Alpaca/ShareGPT 계열
    if "instruction" in obj and "output" in obj:
        inst = (obj.get("instruction") or "").strip()
        inp  = (obj.get("input") or "").strip()
        out  = (obj.get("output") or "").strip()
        user_text = inst if not inp else f"{inst}\n\n{inp}"
        return [{"role":"user","content":user_text},{"role":"assistant","content":out}]

    # 단순 Q/A
    if "question" in obj and "answer" in obj:
        q = (obj.get("question") or "").strip()
        a = (obj.get("answer") or "").strip()
        return [{"role":"user","content":q},{"role":"assistant","content":a}]

    # fallback: 무시
    return []

def load_jsonl_as_texts(path: str) -> Dataset:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msgs = to_messages(obj)
            if not msgs:
                continue

            # 시스템 메시지는 너무 길면 잘라서 과적합/낭비 방지
            trimmed = []
            sys_budget = 400  # 토큰 기준은 아님, 대략적인 길이 제한
            for m in msgs:
                if m["role"] == "system" and len(m["content"]) > sys_budget:
                    trimmed.append({"role":"system", "content": m["content"][:sys_budget]})
                else:
                    trimmed.append(m)

            # chat 템플릿 → 학습 문자열로 변환 (generation 프롬프트 X)
            text = tokenizer.apply_chat_template(
                trimmed, tokenize=False, add_generation_prompt=False
            )
            text = text.strip()
            if text:
                rows.append({"text": text})

    # 간단 분리(무작위 셔플)
    random.shuffle(rows)
    n_total = len(rows)
    n_val = max(1000, int(n_total * VAL_SPLIT))  # 최소 1000개 확보(있다면)
    train_rows = rows[n_val:] if n_total > n_val else rows
    # 검증세트는 선택사항. 없으면 trainer가 train만 수행
    val_rows = rows[:n_val] if n_total > n_val else []

    ds_train = Dataset.from_list(train_rows)
    ds_val   = Dataset.from_list(val_rows) if val_rows else None
    return ds_train, ds_val

print("Loading dataset...")
train_ds, eval_ds = load_jsonl_as_texts(DATASET_JSONL)
print(f"Train: {len(train_ds)}  Eval: {0 if eval_ds is None else len(eval_ds)}")

# =========================
# 6) SFT 설정 및 Trainer
# =========================
sft_args = SFTConfig(
    output_dir=OUT_DIR,
    per_device_train_batch_size=20,
    gradient_accumulation_steps=GRAD_ACCUM,
    num_train_epochs=1,              # 고정 스텝으로 돌리고 싶으면 여기 대신 max_steps 사용
    # max_steps=6000,                     # <- 토큰 예산 고정 시 주석 해제하고 위 EPOCHS 주석
    learning_rate=LR,
    lr_scheduler_type="cosine",
    warmup_ratio=0.03,
    logging_steps=LOG_STEPS,
    save_strategy="steps",
    save_steps=SAVE_STEPS,
    save_total_limit=2,
    bf16=True,
    fp16=False,
    optim="paged_adamw_8bit",
    gradient_checkpointing=False,         # 4-bit + 4080이면 보통 불필요 → 속도↑
    report_to="none",
    dataloader_num_workers=0,
    max_seq_length=MAX_SEQ_LEN,
    packing=True,                         # 패딩 낭비 제거 핵심
    seed=SEED,
)

trainer = SFTTrainer(
    model=model,
    args=sft_args,
    train_dataset=train_ds,
    eval_dataset=eval_ds,
    tokenizer=tokenizer,
    dataset_text_field="text",            # 우리가 만든 필드
)

# =========================
# 7) 학습 & 저장
# =========================
train_result = trainer.train()
trainer.save_model(OUT_DIR)              # LoRA 어댑터 저장
tokenizer.save_pretrained(OUT_DIR)

# 선택) 어댑터 병합 저장 — 최종 추론에 단일 가중치로 쓰고 싶을 때
#   (주의: 4-bit 로드는 LoRA 병합 불가. float16/float32 베이스에서 merge 해야 함)
# from peft import AutoPeftModelForCausalLM
# base16 = AutoPeftModelForCausalLM.from_pretrained(OUT_DIR, torch_dtype=torch.float16)
# merged = base16.merge_and_unload()
# merged.save_pretrained(os.path.join(OUT_DIR, "merged_fp16"), safe_serialization=True)

print("Done. Metrics:", train_result.metrics if hasattr(train_result, "metrics") else "N/A")
