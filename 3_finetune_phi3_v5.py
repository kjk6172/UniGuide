# 3_finetune_phi3_v6_topoff_fix.py
# Phi-3 + QLoRA(4-bit) + completion-only (assistant 구간만 학습)

import os, json, random, argparse, torch
from datasets import Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import prepare_model_for_kbit_training, LoraConfig, get_peft_model, TaskType
from trl import SFTTrainer, SFTConfig, DataCollatorForCompletionOnlyLM

def set_seed(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def build_model(model_id, lora_r=8, lora_alpha=16, lora_dropout=0.05):
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    bnb = BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16
    )
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id, quantization_config=bnb, device_map="auto",
        torch_dtype=torch.bfloat16, low_cpu_mem_usage=True, trust_remote_code=True
    )
    mdl.config.use_cache = False
    if hasattr(mdl.config, "attn_implementation"): mdl.config.attn_implementation = "sdpa"

    lora = LoraConfig(
        r=lora_r, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
        bias="none", task_type=TaskType.CAUSAL_LM,
        target_modules=["q_proj","k_proj","v_proj","o_proj"]
    )
    mdl = prepare_model_for_kbit_training(mdl)
    mdl = get_peft_model(mdl, lora)
    return mdl, tok

# ---- 핵심: messages -> 텍스트로 명시적으로 변환 ----
def msgs_to_text(tok, msgs):
    """Phi-3 chat 템플릿으로 프롬프트 문자열 생성(응답은 포함)."""
    return tok.apply_chat_template(
        msgs, tokenize=False, add_generation_prompt=False
    ).strip()

def load_jsonl_as_texts(tok, path):
    rows=[]
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            try:
                obj = json.loads(line)
            except Exception:
                continue
            msgs = obj.get("messages")
            if not isinstance(msgs, list):
                # fallback 스키마 -> messages로 변환
                if "instruction" in obj and "output" in obj:
                    inst=(obj.get("instruction") or "").strip()
                    inp =(obj.get("input") or "").strip()
                    out =(obj.get("output") or "").strip()
                    user = inst if not inp else f"{inst}\n\n{inp}"
                    msgs=[{"role":"user","content":user},{"role":"assistant","content":out}]
                elif "question" in obj and "answer" in obj:
                    q=(obj.get("question") or "").strip()
                    a=(obj.get("answer") or "").strip()
                    msgs=[{"role":"user","content":q},{"role":"assistant","content":a}]
                else:
                    continue
            # role/공백 정리
            clean=[]
            for m in msgs:
                role=(m.get("role","") or "").lower().strip()
                content=(m.get("content","") or "").strip()
                if not content: continue
                if role not in {"system","user","assistant"}:
                    role="user" if role in {"human"} else "assistant"
                clean.append({"role":role,"content":content})
            if not clean: continue

            text = msgs_to_text(tok, clean)
            if text: rows.append({"text": text})

    ds = Dataset.from_list(rows)
    n=len(ds); val = max(1000, int(n*0.1)) if n>1500 else 0
    return (ds.select(range(val,n)), ds.select(range(val))) if val else (ds,None)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/phi-3-mini-4k-instruct")
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--max_len", type=int, default=640)     # 512→640로 살짝 여유
    ap.add_argument("--bsz", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--lora_r", type=int, default=8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    set_seed(args.seed)

    print("Loading model/tokenizer...")
    model, tok = build_model(args.model, lora_r=args.lora_r)

    print("Loading dataset...")
    train_ds, eval_ds = load_jsonl_as_texts(tok, args.data)
    print(f"Train: {len(train_ds)}  Eval: {0 if eval_ds is None else len(eval_ds)}")

    # ---- 핵심: 응답만 학습하도록 정확한 키 지정 ----
    # Phi-3 템플릿에서 답변 직전 토큰은 "<|assistant|>"
    collator = DataCollatorForCompletionOnlyLM(
        response_template="<|assistant|>",   # 정확한 태그
        tokenizer=tok
    )

    sft = SFTConfig(
        output_dir=args.out,
        per_device_train_batch_size=args.bsz,
        gradient_accumulation_steps=1,
        max_steps=args.steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=50,
        save_strategy="steps",
        save_steps=500,
        save_total_limit=2,
        bf16=True, fp16=False,
        optim="paged_adamw_8bit",
        gradient_checkpointing=False,
        report_to="none",
        dataloader_num_workers=args.workers,
        max_seq_length=args.max_len,
        packing=False,                    # ✅ collator와 함께는 반드시 False
        seed=args.seed,
    )

    trainer = SFTTrainer(
        model=model,
        tokenizer=tok,
        args=sft,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=collator,
        dataset_text_field="text",        # 우리가 만든 텍스트 필드
    )

    resume = os.path.exists(os.path.join(args.out, "adapter_model.safetensors"))
    print("Training (resume:", resume, ") ...")
    trainer.train(resume_from_checkpoint=resume)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print("Done.")

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
