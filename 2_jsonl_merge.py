import os
import json

input_dir = "C:/PennGPT/json_l_files" 
output_file = "C:/PennGPT/combined_jsonl_finetune/combined_dataset.jsonl"

with open(output_file, "w", encoding="utf-8") as fout:
    for filename in os.listdir(input_dir):
        if filename.endswith(".jsonl"):
            path = os.path.join(input_dir, filename)
            with open(path, "r", encoding="utf-8") as fin:
                for line in fin:
                    fout.write(line)

print(f"병합 완료: {output_file}")
