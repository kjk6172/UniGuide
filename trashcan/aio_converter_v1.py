import os
import requests
import json
from bs4 import BeautifulSoup

# 사용할 LLM 모델 설정 (Ollama 서버에서 실행 중인 모델 이름)
DEFAULT_MODEL = "dolphin-mixtral:8x7b"
# DEFAULT_MODEL = "mistral"

# 본문 텍스트 추출
# URL에서 HTML을 가져와 본문 텍스트'만' 추출
def extract_main_text_from_url(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=10)
    res.raise_for_status()
    soup = BeautifulSoup(res.text, "html.parser")

    candidates = [
        soup.find("main"),
        soup.find("article"),
        soup.find("div", class_="content"),
        soup.find("div", class_="container"),
        soup.body
    ]

    for candidate in candidates:
        if candidate:
            text = candidate.get_text(separator="\n", strip=True)
            if len(text.split()) > 30:
                return text
    return "[본문을 추출할 수 없습니다]"

# Q/A 생성
def generate_qa_from_text(text, model=DEFAULT_MODEL, n_questions=5):
    system_prompt = "You are a university info assistant. Generate clear Q&A pairs."
    user_prompt = f"""
Read the following university-related text and generate {n_questions} question-answer pairs in JSON format like:

[
  {{"question": "...", "answer": "..."}},
  ...
]

Text:
{text[:3000]}  # 길이 제한 (Ollama context 제한 고려)
"""
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False
        }
    )
    res = response.json()["response"]
    try:
        qa_json = json.loads(res)
    except:
        print("LLM 응답을 JSON으로 파싱 실패함. 원문 출력:\n", res)
        return []

    return qa_json

# Q/A를 JSONL 형식으로 변환하여 저장
def convert_qa_to_jsonl(qa_pairs, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        for pair in qa_pairs:
            line = {
                "messages": [
                    {"role": "user", "content": pair["question"]},
                    {"role": "assistant", "content": pair["answer"]}
                ]
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    print(f"JSONL 저장 완료: {output_path}")

# URL과 저장 폴더 설정
url = "https://liveon.psu.edu/university-park/housing"
output_dir = "C:/PennGPT/jsonl_files_finetune"
os.makedirs(output_dir, exist_ok=True)

# Step 1. 텍스트 추출
text = extract_main_text_from_url(url)

# Step 2. 로컬 LLM으로 Q/A 생성
qa = generate_qa_from_text(text, model=DEFAULT_MODEL)

# Step 3. 저장
base_name = "housing_info_2"
with open(os.path.join("C:/PennGPT/text_files", f"{base_name}.txt"), "w", encoding="utf-8") as f:
    f.write(text)

with open(os.path.join("C:/PennGPT/json_files", f"{base_name}.json"), "w", encoding="utf-8") as f:
    json.dump(qa, f, indent=2, ensure_ascii=False)

convert_qa_to_jsonl(qa, os.path.join(output_dir, f"{base_name}.jsonl"))
