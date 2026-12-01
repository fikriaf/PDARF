import os
import re


def extract_section(text, start_pattern, end_patterns):
    start_match = re.search(start_pattern, text, re.IGNORECASE)
    if not start_match:
        return ""
    start_idx = start_match.end()

    end_idx = len(text)
    for end_pattern in end_patterns:
        match = re.search(end_pattern, text[start_idx:], re.IGNORECASE)
        if match:
            end_idx = min(end_idx, start_idx + match.start())

    return text[start_idx:end_idx].strip()


def count_words(text):
    return len(text.split())


dir_path = "D:\\UPJ\\JURNAL SINTA (BARU)\\CONTOH SINTA 1"
files = [f for f in os.listdir(dir_path) if f.endswith(".txt")]

results = []

for file in files:
    with open(os.path.join(dir_path, file), "r", encoding="utf-8") as f:
        content = f.read()

    # Find Introduction
    intro_start = r"(\n1\s+Introduction|\nI\.\s+INTRODUCTION|\n1\.\s+Introduction)"
    intro_ends = [r"\n2\s+", r"\nII\.\s+", r"\n2\.\s+"]
    intro_text = extract_section(content, intro_start, intro_ends)
    intro_words = count_words(intro_text)

    # Find Research Method / Methodology
    method_start = r"(\n2\s+Research Method|\nII\.\s+METHODOLOGY|\n2\.\s+Method|\n3\s+Method|\nIII\.\s+METHOD)"
    method_ends = [r"\n3\s+", r"\nIII\.\s+", r"\n4\s+", r"\nIV\.\s+"]
    method_text = extract_section(content, method_start, method_ends)
    method_words = count_words(method_text)

    # if not found, try a more generic approach
    if method_words == 0:
        method_start = r"(\n\d+\.?\s+(?:Research )?Method(?:ology)?(?:s)?)"
        method_ends = [r"\n\d+\.?\s+Result", r"\n[IVX]+\.\s+RESULT"]
        method_text = extract_section(content, method_start, method_ends)
        method_words = count_words(method_text)

    results.append(
        {"file": file, "intro_words": intro_words, "method_words": method_words}
    )

for res in results:
    print(f"File: {res['file']}")
    print(f"  Introduction words: {res['intro_words']}")
    print(f"  Methodology words: {res['method_words']}")
