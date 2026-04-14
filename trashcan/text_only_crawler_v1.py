import os
import requests
from bs4 import BeautifulSoup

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

# 🔧 저장 폴더 설정
output_dir = "C:\Users\nkjsd\OneDrive\바탕 화면\PennGPT\text_files"
os.makedirs(output_dir, exist_ok=True)

url = "https://liveon.psu.edu/university-park/manage-your-hfs-contract"
text = extract_main_text_from_url(url)

output_path = os.path.join(output_dir, "hfs_contract.txt")

with open(output_path, "w", encoding="utf-8") as f:
    f.write(text)

print(f"본문 텍스트 추출 완료: {output_path}")
