import json
import re
from collections import Counter


def explore_lsos_candidates(json_path):
    print(f"正在分析数据集: {json_path}")
    with open(json_path, "r", encoding="utf-8", errors="surrogatepass") as file:
        dataset = json.load(file)

    lsos_counter = Counter()

    # 定义正则模式：捕捉包含指示代词或逻辑词的选项
    # 匹配包含 all, none, both, neither, above, these, them 等词的选项
    keyword_pattern = re.compile(r'\b(all|none|both|neither|above|these|them)\b', re.IGNORECASE)
    # 匹配字母组合，如 "a and b", "b or c", "both a & b" 等
    combination_pattern = re.compile(r'\b([a-d]\s+(and|or|&)\s+[a-d])\b', re.IGNORECASE)

    for doc in dataset:
        if "answers" in doc and isinstance(doc["answers"], dict):
            for key, text in doc["answers"].items():
                text_lower = str(text).lower().strip()

                # 过滤条件：通常 LSOS 的文本非常短（少于 10 个单词）
                word_count = len(text_lower.split())
                if word_count < 10:
                    # 如果命中了我们猜测的模式
                    if keyword_pattern.search(text_lower) or combination_pattern.search(text_lower):
                        lsos_counter[text_lower] += 1

    # 打印统计结果
    print("\n=== 疑似 LSOS 选项及其出现频次 ===")
    if not lsos_counter:
        print("未发现匹配的疑似 LSOS 选项。")
    else:
        # 打印出现次数最多的前 50 个
        for text, count in lsos_counter.most_common(50):
            print(f"频次: {count:<5d} | 文本: '{text}'")


if __name__ == "__main__":
    # 请替换为您实际的数据集路径
    dataset_file = "jsons/tqa_ndq.json"
    explore_lsos_candidates(dataset_file)