import os

dir_path = "D:\\UPJ\\JURNAL SINTA (BARU)\\CONTOH SINTA 1"
files = [f for f in os.listdir(dir_path) if f.endswith(".txt")]

for file in files:
    with open(os.path.join(dir_path, file), "r", encoding="utf-8") as f:
        lines = f.readlines()

    intro_start = -1
    method_start = -1
    result_start = -1

    for i, line in enumerate(lines):
        if line.strip() == "Introduction":
            intro_start = i
        elif (
            line.strip() == "Research Method"
            or line.strip() == "Method"
            or line.strip() == "Methodology"
        ):
            method_start = i
        elif (
            line.strip() == "Result and Discussion"
            or line.strip() == "Results and Discussion"
            or line.strip() == "Results"
            or line.strip() == "Result"
        ):
            result_start = i

    intro_words = 0
    if intro_start != -1 and method_start != -1:
        intro_text = " ".join(lines[intro_start + 1 : method_start])
        intro_words = len(intro_text.split())

    method_words = 0
    if method_start != -1 and result_start != -1:
        method_text = " ".join(lines[method_start + 1 : result_start])
        method_words = len(method_text.split())

    print(f"File: {file}")
    print(f"  Introduction words: {intro_words}")
    print(f"  Methodology words: {method_words}")
