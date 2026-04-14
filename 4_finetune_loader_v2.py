# 4_finetune_loader_v4.py
# Usage:
#   python 4_finetune_loader_v4.py --adapter "C:\PennGPT\finetuned_phi3_fast"
#   python 4_finetune_loader_v4.py --merged  "C:\PennGPT\finetuned_phi3_fast\merged_fp16"
# Optional:
#   --temp 0.2 --top_p 0.9 --max_new_tokens 384 --system "You are ..."

import argparse, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "microsoft/phi-3-mini-4k-instruct"

def load_model(base, adapter=None, merged=None):
    if (adapter is None) == (merged is None):
        print("Please pass exactly one of --adapter or --merged."); sys.exit(1)

    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    if adapter:
        bnbc = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
        mdl = AutoModelForCausalLM.from_pretrained(
            base, quantization_config=bnbc, device_map="auto",
            torch_dtype=torch.bfloat16, trust_remote_code=True
        )
        mdl = PeftModel.from_pretrained(mdl, adapter)
    else:
        mdl = AutoModelForCausalLM.from_pretrained(
            merged, device_map="auto", torch_dtype=torch.float16, trust_remote_code=True
        )

    mdl.config.use_cache = True
    if hasattr(mdl.config, "attn_implementation"):
        mdl.config.attn_implementation = "sdpa"
    return tok, mdl

def build_inputs(tok, messages):
    # 1) 템플릿으로 프롬프트 문자열 생성
    prompt_text = tok.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True
    )
    # 2) tokenizer로 실제 텐서 생성 (attention_mask 포함)
    enc = tok(
        prompt_text,
        return_tensors="pt",
        padding=True,
        truncation=True
    )
    return enc

def get_stop_ids(tok):
    ids = [tok.eos_token_id]
    for t in ["<|end|>"]:
        try:
            tid = tok.convert_tokens_to_ids(t)
            if tid is not None and tid != tok.eos_token_id:
                ids.append(tid)
        except Exception:
            pass
    # 중복 제거
    return list(dict.fromkeys([i for i in ids if i is not None]))

def generate(mdl, tok, messages, max_new_tokens, temperature, top_p):
    enc = build_inputs(tok, messages)
    enc = {k: v.to(mdl.device) for k, v in enc.items()}

    stop_ids = get_stop_ids(tok)

    with torch.inference_mode():
        out = mdl.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.2,
            no_repeat_ngram_size=6,
            eos_token_id=stop_ids,
            pad_token_id=tok.eos_token_id,
        )

    full = tok.decode(out[0], skip_special_tokens=True)
    # 마지막 어시스턴트만 추출 (템플릿 구분자 기준)
    marker = "<|assistant|>"
    cut = full.rfind(marker)
    text = full[cut + len(marker):].strip() if cut != -1 else full.strip()
    # 종료 토큰 문자열 제거
    for t in ["<|end|>"]:
        text = text.replace(t, "").strip()
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--merged", type=str, default=None)
    ap.add_argument("--base", type=str, default=BASE)
    ap.add_argument("--system", type=str, default="You are a helpful assistant specialized in Penn State information. Answer concisely and factually.")
    ap.add_argument("--temp", type=float, default=0.3)
    ap.add_argument("--top_p", type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    args = ap.parse_args()

    tok, mdl = load_model(args.base, adapter=args.adapter, merged=args.merged)

    messages = [{"role": "system", "content": args.system}]
    print("Ready. Type your question.\nCommands: /reset  /exit")

    while True:
        try:
            usr = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye"); break

        if not usr:
            continue
        cmd = usr.lower()
        if cmd in ("/exit", "/quit"): print("Bye"); break
        if cmd == "/reset":
            messages = [{"role": "system", "content": args.system}]
            print("(conversation reset)"); continue

        messages.append({"role": "user", "content": usr})
        ans = generate(mdl, tok, messages, args.max_new_tokens, args.temp, args.top_p)
        print("Assistant:", ans)
        messages.append({"role": "assistant", "content": ans})

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
