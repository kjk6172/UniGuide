import os
import json
import requests
from bs4 import BeautifulSoup

# 사용할 로컬 모델 이름 (Ollama에 실행 중이어야 함)
# DEFAULT_MODEL = "dolphin-mixtral:8x7b" # 그나마 스윗스팟
DEFAULT_MODEL = "mistral" # 빠르지만 성능 떨어짐
# DEFAULT_MODEL = "deepseek-r1:14b" # thinking이라 성능 좋지만 진짜 개느림

# 폴더 경로 지정
TEXT_DIR = "C:/PennGPT/text_files"
JSON_DIR = "C:/PennGPT/json_files"
JSONL_DIR = "C:/PennGPT/json_l_files"
URL_LIST_PATH = "C:/PennGPT/url_list.txt"

# HTML에서 주요 본문 추출
def extract_main_text_from_url(url):
    headers = {"User-Agent": "Mozilla/5.0"}
    res = requests.get(url, headers=headers, timeout=20)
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

# Ollama 로컬 모델에 QA 요청
def generate_qa_from_text(text, model=DEFAULT_MODEL, n_questions=10):
    system_prompt = (
        "You are a helpful assistant that creates factual Q/A pairs from academic website content.\n\n"
        "Given a block of text from a university website, generate exactly 10 question and answer pairs.\n"
        "Output must be a valid JSON array like the following:\n\n"
        '[\n'
        '  { "question": "First question?", "answer": "Answer to first question." },\n'
        '  { "question": "Second question?", "answer": "Answer to second question." },\n'
        '  { "question": "Third question?", "answer": "Answer to third question." },\n'
        '  { "question": "Fourth question?", "answer": "Answer to fourth question." },\n'
        '  { "question": "Fifth question?", "answer": "Answer to fifth question." }\n'
        '  { "question": "Sixth question?", "answer": "Answer to Sixth question." },\n'
        '  { "question": "Seventh question?", "answer": "Answer to Seventh question." },\n'
        '  { "question": "Eighth question?", "answer": "Answer to Eighth question." },\n'
        '  { "question": "Nineth question?", "answer": "Answer to Nineth question." },\n'
        '  { "question": "Tenth question?", "answer": "Answer to Tenth question." }\n'
        ']\n\n'
        "Only return valid JSON, with no commentary or additional text."
    )

    user_prompt = f"Context:\n{text[:3000]}\n\nGive me {n_questions} Q&A pairs in JSON format:"

    # Ollama API 호출 및 요청 보내기
    response = requests.post(
        "http://localhost:11434/api/generate",
        json={
            "model": model,
            "prompt": user_prompt,
            "system": system_prompt,
            "stream": False
        }
    )
    res = response.json()
    content = res.get("response", "")

    # 답변 파싱 + 후처리 로직
    try:
        qa_raw = json.loads(content)

        if isinstance(qa_raw, list):
            return qa_raw

        elif isinstance(qa_raw, dict):
            # dict 형식 → "question1", "answer1" 형태일 수 있으니 변환 시도
            qa_list = []
            i = 1
            while f"question{i}" in qa_raw and f"answer{i}" in qa_raw:
                q = qa_raw[f"question{i}"]
                a = qa_raw[f"answer{i}"]
                qa_list.append({ "question": q, "answer": a })
                i += 1
            if qa_list:
                return qa_list
            else:
                print("dictionary 형식이지만 변환 실패: 필요한 키 없음")
                return []

        else:
            print("예상치 못한 JSON 구조:", type(qa_raw))
            return []

    except json.JSONDecodeError:
        print("JSON 파싱 실패. 출력 내용:")
        print(content)
        return []


    # return qa_list

# JSONL 저장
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

# 전체 자동화 파이프라인
with open(URL_LIST_PATH, "r", encoding="utf-8") as f:
    for line in f:
        if not line.strip(): continue
        url, base_name = map(str.strip, line.strip().split(","))

        print(f"Processing: {base_name} ({url})")

        # 1. 텍스트 추출
        text = extract_main_text_from_url(url)
        with open(os.path.join(TEXT_DIR, f"{base_name}.txt"), "w", encoding="utf-8") as f_text:
            f_text.write(text)

        # 2. QA 생성
        qa_pairs = generate_qa_from_text(text)

        # 3. .json 저장
        with open(os.path.join(JSON_DIR, f"{base_name}.json"), "w", encoding="utf-8") as f_json:
            json.dump(qa_pairs, f_json, indent=2, ensure_ascii=False)

        # 4. .jsonl 저장 (파인튜닝용)
        convert_qa_to_jsonl(qa_pairs, os.path.join(JSONL_DIR, f"{base_name}.jsonl"))

        print(f"완료: {base_name}\n")