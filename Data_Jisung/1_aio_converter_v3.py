# 1_aio_converter_v3.py
import os
import re
import json
import time
import random
import traceback
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup

# --------------------
# 경로 및 기본 설정
# --------------------
DEFAULT_MODEL = "mistral"
N_QUESTIONS = 10

BASE_DIR = "C:/PennGPT"
TEXT_DIR = os.path.join(BASE_DIR, "text_files")
JSON_DIR = os.path.join(BASE_DIR, "json_files")
JSONL_DIR = os.path.join(BASE_DIR, "json_l_files")
URL_LIST_PATH = os.path.join(BASE_DIR, "url_list.txt")
FAILED_LOG_PATH = os.path.join(BASE_DIR, "url_failed_list.txt")
RUN_LOG_PATH = os.path.join(BASE_DIR, "crawler_run.log")

# 보안/로그인 도메인 및 경로 차단 규칙
BLOCK_HOST_PREFIXES = (
    "secure.", "login.", "idp.", "sso.", "accounts.",
    "auth.", "my.", "canvas.", "weblogin."
)
BLOCK_PATH_KEYWORDS = (
    "login", "signin", "sign-in", "account",
    "checkout", "donate", "gift", "give", "navfrm"
)

# 요청 세션
SESSION = requests.Session()
SESSION.headers.update({
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
})

# --------------------
# 유틸
# --------------------
def safe_mkdir(p: str):
    try:
        os.makedirs(p, exist_ok=True)
    except Exception:
        pass

def log_append(path: str, line: str):
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(line.rstrip() + "\n")
    except Exception:
        # 로그 기록 실패도 중단하지 않음
        pass

def is_crawlable(url: str) -> bool:
    try:
        u = urlparse(url)
        host = u.netloc.lower()
        if any(host.startswith(pref) for pref in BLOCK_HOST_PREFIXES):
            return False
        if any(key in u.path.lower() for key in BLOCK_PATH_KEYWORDS):
            return False
        return True
    except Exception:
        return False

def fetch_html(url: str, max_retries=3, timeout=25):
    if not is_crawlable(url):
        return None, "blocked"

    for attempt in range(max_retries):
        try:
            res = SESSION.get(url, timeout=timeout, allow_redirects=True)
            ct = res.headers.get("Content-Type", "")
            if res.status_code in (401, 403):
                return None, f"forbidden_{res.status_code}"
            if res.status_code in (429, 503):
                time.sleep(2 ** attempt + random.random())
                continue
            if res.status_code != 200:
                return None, f"http_{res.status_code}"
            if "text/html" not in ct:
                return None, "not_html"
            return res.text, "ok"
        except requests.RequestException:
            time.sleep(1.0 + attempt * 0.5)
    return None, "network_error"

def extract_main_text_from_html(html: str) -> str:
    try:
        soup = BeautifulSoup(html, "html.parser")
        candidates = [
            soup.find("main"),
            soup.find("article"),
            soup.find("div", class_="content"),
            soup.find("div", class_="container"),
            soup.body,
        ]
        for node in candidates:
            if not node:
                continue
            text = node.get_text(separator="\n", strip=True)
            if len(text.split()) > 30:
                return text
        return "[본문을 추출할 수 없습니다]"
    except Exception:
        return "[본문을 추출할 수 없습니다]"

# --------------------
# JSON 보정 파서
# --------------------
def extract_json_array(text: str):
    # 코드펜스 제거
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I)
    # 배열만 추출
    start, end = text.find("["), text.rfind("]")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("JSON array not found")
    arr_txt = text[start:end+1]
    # 스마트 따옴표 보정
    arr_txt = arr_txt.replace("“", "\"").replace("”", "\"").replace("’", "'")
    # 트레일링 콤마 보정
    arr_txt = re.sub(r",\s*\]", "]", arr_txt)
    arr_txt = re.sub(r",\s*}", "}", arr_txt)
    return json.loads(arr_txt)

# --------------------
# Ollama 호출
# --------------------
def ollama_generate(model: str, system_prompt: str, user_prompt: str, num_predict=2048):
    try:
        resp = SESSION.post(
            "http://localhost:11434/api/generate",
            json={
                "model": model,
                "system": system_prompt,
                "prompt": user_prompt,
                "stream": False,
                "format": "json",
                "options": {
                    "num_predict": num_predict,
                    "temperature": 0.2
                }
            },
            timeout=120
        )
        return resp.json()
    except Exception as e:
        return {"error": str(e)}

def generate_qa_from_text(text: str, model: str = DEFAULT_MODEL, n_questions: int = N_QUESTIONS):
    system_prompt = (
        "You are a helpful assistant that creates factual Q/A pairs from academic website content.\n\n"
        f"Return a valid JSON array with exactly {n_questions} objects.\n"
        "Each object must have keys \"question\" and \"answer\".\n"
        "Do not include any content before or after the JSON array.\n"
        "Using the information on the website, write the answer as detailed as possible."
    )
    base_context = text[:12000]  # 과도한 길이 방지

    def build_user_prompt(k):
        return (
            f"Context:\n{base_context}\n\n"
            f"Generate exactly {k} Q&A pairs. "
            "Output a JSON array of objects like: "
            "[{\"question\":\"...\",\"answer\":\"...\"}, ...]."
        )

    # 1차 생성
    res = ollama_generate(model, system_prompt, build_user_prompt(n_questions))
    content = res.get("response", "")
    qa_pairs = []
    if content:
        try:
            qa_pairs = extract_json_array(content)
        except Exception:
            # 파싱 실패는 빈 리스트로 진행(중단 금지)
            log_append(RUN_LOG_PATH, "WARN parse_fail_first")
            qa_pairs = []

    # 부족하면 추가 생성(append)
    if len(qa_pairs) < n_questions:
        missing = n_questions - len(qa_pairs)
        # 이미 생성된 항목을 알려주고 나머지만 생성하도록 유도
        try:
            res2 = ollama_generate(
                model,
                system_prompt,
                (
                    f"I already have {len(qa_pairs)} items: {json.dumps(qa_pairs, ensure_ascii=False)}\n"
                    f"Append the remaining {missing} items to reach exactly {n_questions}. "
                    "Return ONLY the missing items as a JSON array."
                )
            )
            content2 = res2.get("response", "")
            if content2:
                try:
                    more = extract_json_array(content2)
                except Exception:
                    more = []
                qa_pairs.extend(more)
        except Exception:
            pass

    # 초과면 잘라내기, 부족해도 그대로 반환(중단 금지)
    if len(qa_pairs) > n_questions:
        qa_pairs = qa_pairs[:n_questions]

    # 안전 필터링: 키 보정
    cleaned = []
    for it in qa_pairs:
        if isinstance(it, dict):
            q = str(it.get("question", "")).strip()
            a = str(it.get("answer", "")).strip()
            if q and a:
                cleaned.append({"question": q, "answer": a})
    return cleaned

# --------------------
# 출력 저장
# --------------------
def save_text(base_name: str, text: str):
    try:
        with open(os.path.join(TEXT_DIR, f"{base_name}.txt"), "w", encoding="utf-8") as f:
            f.write(text)
    except Exception:
        pass

def save_json(base_name: str, qa_pairs):
    try:
        with open(os.path.join(JSON_DIR, f"{base_name}.json"), "w", encoding="utf-8") as f:
            json.dump(qa_pairs, f, indent=2, ensure_ascii=False)
    except Exception:
        pass

def save_jsonl(base_name: str, qa_pairs):
    try:
        out_path = os.path.join(JSONL_DIR, f"{base_name}.jsonl")
        with open(out_path, "w", encoding="utf-8") as f:
            for pair in qa_pairs:
                line = {
                    "messages": [
                        {"role": "user", "content": pair["question"]},
                        {"role": "assistant", "content": pair["answer"]},
                    ]
                }
                f.write(json.dumps(line, ensure_ascii=False) + "\n")
    except Exception:
        pass

# --------------------
# 메인 루프
# --------------------
def main():
    for d in (TEXT_DIR, JSON_DIR, JSONL_DIR):
        safe_mkdir(d)

    # 실패 로그 파일 초기 생성(존재해도 append로 사용)
    safe_mkdir(BASE_DIR)
    if not os.path.exists(FAILED_LOG_PATH):
        open(FAILED_LOG_PATH, "a", encoding="utf-8").close()
    if not os.path.exists(RUN_LOG_PATH):
        open(RUN_LOG_PATH, "a", encoding="utf-8").close()

    line_no = 0
    try:
        with open(URL_LIST_PATH, "r", encoding="utf-8") as f:
            for raw in f:
                line_no += 1
                line = raw.strip()
                if not line:
                    continue

                # URL과 base_name 파싱: URL에 콤마가 있을 수 있으니 오른쪽에서 1회 분리
                try:
                    url, base_name = line.rsplit(",", 1)
                    url = url.strip()
                    base_name = base_name.strip()
                except Exception:
                    log_append(RUN_LOG_PATH, f"WARN bad_line_format L{line_no}: {line}")
                    log_append(FAILED_LOG_PATH, line)  # 원문 기록
                    continue

                try:
                    print(f"Processing: {base_name} ({url})")
                    html, status = fetch_html(url)

                    if status != "ok" or not html:
                        log_append(RUN_LOG_PATH, f"SKIP {url} status={status}")
                        log_append(FAILED_LOG_PATH, url)
                        continue

                    text = extract_main_text_from_html(html)
                    if text.startswith("[본문을 추출할 수 없습니다]"):
                        save_text(base_name, text)  # 원인 추적용 저장
                        log_append(RUN_LOG_PATH, f"WARN no_main_text {url}")
                        # 그래도 QA 생성 시도는 불필요하니 실패로 기록하고 skip
                        log_append(FAILED_LOG_PATH, url)
                        continue
                    else:
                        save_text(base_name, text)

                    qa_pairs = generate_qa_from_text(text, DEFAULT_MODEL, N_QUESTIONS)
                    if not qa_pairs:
                        log_append(RUN_LOG_PATH, f"WARN empty_qa {url}")
                        log_append(FAILED_LOG_PATH, url)
                        continue

                    save_json(base_name, qa_pairs)
                    save_jsonl(base_name, qa_pairs)
                    print(f"완료: {base_name}\n")

                    # 예의상 짧은 랜덤 딜레이(부하 완화). 너무 길게 하지 않음.
                    time.sleep(0.2 + random.random() * 0.3)

                except Exception as e:
                    # 어떤 예외도 전체 실행을 중단하지 않음
                    log_append(RUN_LOG_PATH, f"ERROR {url} {repr(e)}")
                    log_append(RUN_LOG_PATH, traceback.format_exc())
                    log_append(FAILED_LOG_PATH, url)
                    continue

    except Exception as e:
        # url_list 읽기 단계의 예외도 중단하지 않음
        log_append(RUN_LOG_PATH, f"FATAL read_list {repr(e)}")
        log_append(RUN_LOG_PATH, traceback.format_exc())

if __name__ == "__main__":
    main()
