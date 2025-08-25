import os

def load_student_texts(folder_path="assignments"):
    student_texts = {}
    for filename in os.listdir(folder_path):
        if filename.endswith(".txt"):
            student_id = os.path.splitext(filename)[0]
            with open(os.path.join(folder_path, filename), "r", encoding="utf-8") as f:
                student_texts[student_id] = f.read().strip()
    return student_texts
