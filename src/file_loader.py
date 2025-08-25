import os
from typing import Dict

def load_student_texts(folder_path: str) -> Dict[str, str]:
    student_texts = {}
    if not os.path.isdir(folder_path):
        return student_texts

    for filename in sorted(os.listdir(folder_path)):
        if filename.lower().endswith(".txt"):
            sid = os.path.splitext(filename)[0]  # "student1"
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                student_texts[sid] = f.read().strip()
    return student_texts
