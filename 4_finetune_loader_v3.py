# chat_phi3_minimal.py
# Usage:
#   python chat_phi3_minimal.py --adapter "C:\PennGPT\finetuned_phi3_fast"
#   python chat_phi3_minimal.py --merged  "C:\PennGPT\finetuned_phi3_fast\merged_fp16"
# Options:
#   --temp 0.2 --top_p 0.9 --max_new_tokens 320 --k 0 --system "You are ..."

import argparse, collections, sys, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from peft import PeftModel

BASE = "microsoft/phi-3-mini-4k-instruct"

def load_model(base, adapter=None, merged=None):
    if (adapter is None) == (merged is None):
        raise SystemExit("Pass exactly one of --adapter or --merged")
    tok = AutoTokenizer.from_pretrained(base, trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token = tok.eos_token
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
    enc = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
    )
    return enc

def stop_ids(tok):
    ids = [tok.eos_token_id]
    try:
        end_id = tok.convert_tokens_to_ids("<|end|>")
        if end_id is not None: ids.append(end_id)
    except Exception: pass
    # dedup & valid
    return [i for i in dict.fromkeys(ids) if i is not None]

def generate(mdl, tok, messages, max_new_tokens, temperature, top_p):
    enc = build_inputs(tok, messages).to(mdl.device)
    with torch.inference_mode():
        out = mdl.generate(
            enc,
            max_new_tokens=max_new_tokens,
            do_sample=(temperature > 0),
            temperature=temperature,
            top_p=top_p,
            repetition_penalty=1.1,
            no_repeat_ngram_size=6,
            eos_token_id=stop_ids(tok),
            pad_token_id=tok.eos_token_id,
        )
    # 입력 이후 새로 생성된 부분만 디코드 → 에코 제거
    gen_only = out[0, enc.shape[1]:]
    text = tok.decode(gen_only, skip_special_tokens=True).replace("<|end|>", "").strip()
    return text

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", type=str, default=None)
    ap.add_argument("--merged", type=str, default=None)
    ap.add_argument("--base",   type=str, default=BASE)
    ap.add_argument("--system", type=str,
        default="You are a helpful assistant specialized in Penn State information. Answer concisely and factually.")
    ap.add_argument("--temp",   type=float, default=0.2)
    ap.add_argument("--top_p",  type=float, default=0.9)
    ap.add_argument("--max_new_tokens", type=int, default=320)
    ap.add_argument("--k", type=int, default=0, help="remember last k turns (0 = stateless)")
    args = ap.parse_args()

    tok, mdl = load_model(args.base, adapter=args.adapter, merged=args.merged)

    # 최근 k턴 버퍼 (원하면 0이 아닌 값으로)
    history = collections.deque(maxlen=max(0, args.k*2))  # user/assistant 쌍 단위로 2개씩 저장

    print("Chat ready. Type your question. Commands: /reset, /exit")
    while True:
        try:
            user = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nBye"); break
        if not user: continue
        if user.lower() in ("/exit", "/quit"): print("Bye"); break
        if user.lower() == "/reset":
            history.clear(); print("(reset)"); continue

        # 메시지 구성: (stateless) system + user (+선택적 최근 k턴)
        messages = [{"role":"system", "content": args.system}]
        if args.k > 0:
            # history: [ {"role":"user",...}, {"role":"assistant",...}, ... ]
            messages.extend(list(history))
        messages.append({"role":"user","content": user})

        ans = generate(mdl, tok, messages, args.max_new_tokens, args.temp, args.top_p)
        print("Assistant:", ans)

        if args.k > 0:
            history.append({"role":"user","content": user})
            history.append({"role":"assistant","content": ans})

if __name__ == "__main__":
    import multiprocessing as mp
    mp.freeze_support()
    main()
