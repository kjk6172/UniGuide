import os
import json

input_dir = "C:/PennGPT/text_files" 
output_file = "C:/PennGPT/combined_text_files_RAG/combined_texts.txt"

with open(output_file, "w", encoding="utf-8") as fout:
    for filename in os.listdir(input_dir):
        if filename.endswith(".txt"):
            path = os.path.join(input_dir, filename)
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)

print(f"병합 완료: {output_file}")
