import os
import argparse
from src.file_loader import load_student_texts
from src.preprocess import clean_text
from src.embedder import embed_texts
from src.clusterer import cluster_by_similarity
from src.reporter import print_groups, save_groups_csv
from src.ocr import images_to_txt


def parse_args():
    ap = argparse.ArgumentParser(description="OCR + Plagiarism clustering pipeline")
    ap.add_argument("--run-ocr", action="store_true", help="Run OCR on images_dir -> txt_dir before clustering")
    ap.add_argument("--images-dir", default="images", help="Folder containing student images (jpg/png)")
    ap.add_argument("--txt-dir", default="assignments", help="Folder to read/write .txt files")
    ap.add_argument("--model", default="all-MiniLM-L6-v2", help="Sentence-Transformer model")
    ap.add_argument("--threshold", type=float, default=0.75, help="Similarity threshold (0..1) for clustering")
    ap.add_argument("--csv", default="results.csv", help="Output CSV path")
    return ap.parse_args()


def main():
    args = parse_args()

    if args.run_ocr:
        print("=== OCR STEP ===")
        images_to_txt(args.images_dir, args.txt_dir)
        print(f"✔ OCR completed. Text files saved in '{args.txt_dir}'")

    print("\n=== LOADING TEXTS ===")
    texts_dict = load_student_texts(args.txt_dir)
    if not texts_dict:
        print(f"⚠️ No .txt files found in: {args.txt_dir}")
        return

    ids, docs = [], []
    for sid, text in texts_dict.items():
        cleaned = clean_text(text)
        if not cleaned.strip():
            print(f"⚠️ Warning: Student {sid} has empty/invalid text after cleaning.")
            continue
        ids.append(sid)
        docs.append(cleaned)

    print(f"✔ Loaded {len(docs)} valid student texts (out of {len(texts_dict)})")

    if not docs:
        print("⚠️ All texts are empty after cleaning. Nothing to process.")
        return

    print("\n=== EMBEDDINGS ===")
    X = embed_texts(docs, model_name=args.model)
    print(f"✔ Generated embeddings for {len(docs)} documents")

    print("\n=== CLUSTERING ===")
    groups = cluster_by_similarity(ids, X, similarity_threshold=args.threshold)
    print(f"✔ Found {len(groups)} plagiarism groups")

    print("\n=== RESULTS ===")
    print_groups(groups)

    # save with text previews
    save_groups_csv(groups, path=args.csv, texts=texts_dict)
    print(f"\n✔ Results saved to {args.csv}")


if __name__ == "__main__":
    main()
