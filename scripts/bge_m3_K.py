import os
import json
from typing import List, Dict, Any
from collections import defaultdict, Counter
import re

import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.manifold import TSNE
import csv

from docx import Document

###########################################################
# =============== 配置区域（请按需修改） ===================
###########################################################

DOCX_PATH = r"COMP_4330SEF_S333F_Lab3_solution.docx"

# 要导出的 K 范围（和 MATLAB 里一致）
K_RANGE = range(5, 15)  # 5,6,...,14

# 输出 CSV 保存目录
OUTPUT_DIR = "tsne_csv_by_K"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# t-SNE 维度和参数
TSNE_N_COMPONENTS = 3
TSNE_RANDOM_STATE = 42
TSNE_PERPLEXITY = 30
TSNE_LEARNING_RATE = 200

###########################################################
# =============== 文本提取 & 关键词标签 ===================
###########################################################

STOPWORDS = set("""
a an the of and or in on to for from with without at by about
this that these those is are was were be been being
as such it its they them he she his her we us our you your
can could may might must will would shall should do does did
have has had having not no yes
""".split())

word_pattern = re.compile(r"[A-Za-z]+")


def extract_text_from_docx(path: str, min_words: int = 6) -> List[str]:
    """从 DOCX 读取段落文本，过滤掉太短的段落。"""
    doc = Document(path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text.split()) > min_words:
            paragraphs.append(text)
    return paragraphs


def build_cluster_label(text_list: List[str], max_label_keywords: int = 3) -> str:
    """基于英文高频词自动为 cluster 生成一个关键词标签。"""
    all_words = []
    for t in text_list:
        words = word_pattern.findall(t.lower())
        words = [
            w for w in words
            if w not in STOPWORDS and len(w) > 3
        ]
        all_words.extend(words)

    if not all_words:
        return "misc"

    counter = Counter(all_words)
    most_common = [w for w, _ in counter.most_common(max_label_keywords)]
    label = " ".join(most_common)
    return label if label else "misc"


###########################################################
# =============== 主导出流程：按 K 生成 CSV ===============
###########################################################

def main():
    # 1) 提取 DOCX 文本
    print(f"Loading DOCX from: {DOCX_PATH}")
    texts = extract_text_from_docx(DOCX_PATH, min_words=6)
    if not texts:
        raise ValueError("No valid texts extracted from DOCX.")
    print(f"Extracted {len(texts)} paragraphs.")

    # 2) 加载嵌入模型（一次就够）
    print("Loading BAAI/bge-m3 model for embeddings...")
    embed_model = SentenceTransformer("BAAI/bge-m3")

    # 3) 计算高维嵌入（对文本只算一次）
    print("Encoding paragraphs to embeddings...")
    embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=True
    )

    # 4) 对高维嵌入做一次 3D t-SNE（注意：这里的 t-SNE 不依赖 K）
    print("Running 3D t-SNE (this may take a while)...")
    tsne = TSNE(
        n_components=TSNE_N_COMPONENTS,
        perplexity=TSNE_PERPLEXITY,
        learning_rate=TSNE_LEARNING_RATE,
        random_state=TSNE_RANDOM_STATE,
        init="random",
        verbose=1,
    )
    tsne_coords = tsne.fit_transform(embeddings)  # shape: (N, 3)
    x = tsne_coords[:, 0]
    y = tsne_coords[:, 1]
    z = tsne_coords[:, 2]

    # 5) 针对每个 K 做 KMeans 聚类 + 导出一份 CSV
    for K in K_RANGE:
        print(f"\n===== Processing K = {K} =====")

        if len(embeddings) < K:
            print(f"  Skip K={K} because embeddings ({len(embeddings)}) < K.")
            continue

        # 5.1 KMeans 聚类（在高维空间）
        kmeans = KMeans(n_clusters=K, random_state=42, n_init=10)
        clusters = kmeans.fit_predict(embeddings)  # shape: (N,)

        # 5.2 为每个簇生成关键词标签
        cluster_to_texts = defaultdict(list)
        for text, cid in zip(texts, clusters):
            cluster_to_texts[int(cid)].append(text)

        cluster_label_map: Dict[int, str] = {}
        for cid in sorted(cluster_to_texts.keys()):
            label = build_cluster_label(cluster_to_texts[cid])
            cluster_label_map[cid] = label

        cluster_labels = np.array(
            [cluster_label_map[int(c)] for c in clusters],
            dtype=object
        )

        # 5.3 导出到 CSV：x, y, z, cluster, cluster_label, text
        out_path = os.path.join(
            OUTPUT_DIR,
            f"bge_m3_docx_embeddings_clusters_K{K}.csv"
        )
        print(f"  Saving CSV for K={K} to: {out_path}")

        with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.writer(f)
            writer.writerow(["x", "y", "z", "cluster", "cluster_label", "text"])
            for i in range(len(texts)):
                writer.writerow([
                    float(x[i]),
                    float(y[i]),
                    float(z[i]),
                    int(clusters[i]),
                    str(cluster_labels[i]),
                    texts[i].replace("\n", " ").strip(),
                ])

    print("\nAll done. CSV files are saved under:", os.path.abspath(OUTPUT_DIR))


if __name__ == "__main__":
    main()