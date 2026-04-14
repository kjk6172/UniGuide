import json

# 기존 Q/A JSON 파일 열기
with open("C:/Users/nkjsd/OneDrive/바탕 화면/PennGPT/psu_cs_qa_dataset.json", "r", encoding="utf-8") as f:
    print("기존 Q/A JSON 파일을 열었습니다.")
    qa_pairs = json.load(f)

# Chat-style JSONL 생성
with open("psu_cs_qa_finetune.jsonl", "w", encoding="utf-8") as f_out:
    for pair in qa_pairs:
        line = {
            "messages": [
                {"role": "user", "content": pair["question"]},
                {"role": "assistant", "content": pair["answer"]}
            ]
        }
        f_out.write(json.dumps(line, ensure_ascii=False) + "\n")

print("JSONL 파일 생성 완료: psu_cs_qa_finetune.jsonl")
