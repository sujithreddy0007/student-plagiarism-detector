import csv

def print_groups(groups):
    """
    Print plagiarism groups in console.
    groups: list of lists of student IDs
    """
    for idx, group in enumerate(groups, 1):
        print(f"Group {idx} → {group}")


def save_groups_csv(groups, path="results.csv", texts=None):
    """
    Save plagiarism groups to CSV.
    - groups: list of lists of student IDs
    - path: output CSV file path
    - texts: optional dict of student_id -> original text (for preview)
    """
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Group", "Student ID", "Text Preview"])

        for idx, group in enumerate(groups, 1):
            for sid in group:
                preview = ""
                if texts and sid in texts:
                    preview = texts[sid][:100].replace("\n", " ") + "..."
                writer.writerow([idx, sid, preview])

    print(f"✔ CSV saved at '{path}'")
