from docx import Document
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import pandas as pd
import numpy as np
from collections import defaultdict, Counter
import re
import os

# ============== 配置部分 ==============
# 1. 文档路径（DOCX）
DOCX_PATH = r"C:\Users\Mike\Desktop\HKMUY4\S333F\L\COMP_4330SEF_S333F_Lab3_solution.docx"

# 2. 输出文件名
CSV_OUTPUT = "bge_m3_docx_embeddings_clusters_with_label.csv"
NPZ_OUTPUT = "bge_m3_docx_embeddings_data.npz"

# 3. 聚类和降维参数
TSNE_PERPLEXITY = 15
KMEANS_CLUSTER_NUM = 5

# 4. cluster_label 中最多包含多少个关键词
MAX_LABEL_KEYWORDS = 3


# ============== 1. 读取 DOCX ==============
def extract_text_from_docx(path, min_words=6):
    doc = Document(path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text.split()) > min_words:
            paragraphs.append(text)
    return paragraphs


texts = extract_text_from_docx(DOCX_PATH, min_words=6)
print(f"📄 从 Word 文档共提取 {len(texts)} 段文本")

if not texts:
    raise ValueError("❌ 没有从 DOCX 中提取到足够长的段落，请检查文件内容或降低 min_words。")


# ============== 2. 生成 BGE-M3 向量 ==============
print("🔄 正在加载 BAAI/bge-m3 模型并生成嵌入向量，请稍候...")
model = SentenceTransformer("BAAI/bge-m3")
embeddings = model.encode(texts, normalize_embeddings=True, show_progress_bar=True)
print("ℹ️ 嵌入 shape:", embeddings.shape)

if embeddings.shape[0] < 3:
    raise ValueError("❌ 有效嵌入数太少，无法进行 t-SNE 降维和聚类。")


# ============== 3. t-SNE 降维成 3D（仅用于可视化） ==============
print("🔄 使用 t-SNE 降维中，这可能需要几分钟...")
perplexity = TSNE_PERPLEXITY
if len(embeddings) <= perplexity:
    perplexity = max(2, len(embeddings) // 2)
    print(f"⚠️ 样本数较少，自动将 perplexity 调整为 {perplexity}")

tsne = TSNE(
    n_components=3,
    learning_rate="auto",
    init="random",
    perplexity=perplexity,
    random_state=42,
)
reduced = tsne.fit_transform(embeddings)


# ============== 4. KMeans 聚类 ==============
cluster_num = KMEANS_CLUSTER_NUM
if len(reduced) < cluster_num:
    cluster_num = max(2, len(reduced) // 2)
    print(f"⚠️ 数据点少于设定聚类数，自动将 cluster_num 调整为 {cluster_num}")

kmeans = KMeans(n_clusters=cluster_num, random_state=42, n_init=10)
labels = kmeans.fit_predict(reduced)

print(f"✅ 完成 KMeans 聚类，共 {cluster_num} 个 cluster")


# ============== 5. 基于关键词自动生成 cluster_label（无 LLM） ==============
STOPWORDS = set("""
a an the of and or in on to for from with without at by about
this that these those is are was were be been being
as such it its they them he she his her we us our you your
can could may might must will would shall should do does did
have has had having not no yes
""".split())

word_pattern = re.compile(r"[A-Za-z]+")


def build_cluster_label(text_list):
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
    most_common = [w for w, _ in counter.most_common(MAX_LABEL_KEYWORDS)]
    label = " ".join(most_common)
    return label if label else "misc"


from collections import defaultdict
cluster_to_texts = defaultdict(list)
for text, cid in zip(texts, labels):
    cluster_to_texts[int(cid)].append(text)

cluster_label_map = {}
for cid in sorted(cluster_to_texts.keys()):
    label = build_cluster_label(cluster_to_texts[cid])
    cluster_label_map[cid] = label
    print(f"📌 cluster {cid} label (keywords): {label}")


# ============== 6. 保存可视化用 CSV ==============
df = pd.DataFrame(reduced, columns=["x", "y", "z"])
df["cluster"] = labels
df["cluster_label"] = [cluster_label_map[int(c)] for c in labels]
df["text"] = texts

df.to_csv(CSV_OUTPUT, index=False, encoding="utf-8-sig")
print(f"✅ 已导出 {CSV_OUTPUT}（给 MATLAB 使用）")

# ============== 7. 保存 RAG 用 NPZ（嵌入 + 文本 + 聚类信息） ==============
np.savez(
    NPZ_OUTPUT,
    embeddings=embeddings,
    texts=np.array(texts, dtype=object),
    clusters=labels,
    cluster_labels=np.array([cluster_label_map[int(c)] for c in labels], dtype=object),
)

print(f"✅ 已导出 {NPZ_OUTPUT}（给 RAG 检索使用）")
print("🎯 预处理完成：下一步运行 RAG 脚本 rag_qa_bgem3.py 即可问答。")