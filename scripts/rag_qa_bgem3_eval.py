import os
import time
import json
import csv
from typing import List, Dict, Any

import numpy as np
from sentence_transformers import SentenceTransformer
from rouge_score import rouge_scorer
import requests

from docx import Document
from sklearn.cluster import KMeans
from collections import defaultdict, Counter
import re

###########################################################
# =============== 配置区域（请按需修改） ===================
###########################################################

# 你的 Word 文档路径
DOCX_PATH = r"COMP_4330SEF_S333F_Lab3_solution.docx"

# 评测集 JSON 文件路径（英文版）
EVAL_SET_PATH = "eval_set_en.json"

# 输出结果 CSV 文件
OUTPUT_METRICS_CSV = "rag_auto_eval_results_en.csv"

# Ollama 服务及本地 LLM 模型列表
OLLAMA_URL = "http://localhost:11434"
LLM_MODELS = [
    "llama2-chinese:latest",
    "gpt-oss:20b",
    "deepseek-r1:32b",
]

# 要尝试的 KMeans 聚类数量范围
K_RANGE = range(5, 14)  # 例如 5~14，可按需修改

# 每道题检索多少条文档片段
TOP_K_RETRIEVE = 6

# 只在控制台里打印部分日志
PRINT_EACH_QUESTION = True

###########################################################
# =============== 工具：评测集 & 评分函数 =================
###########################################################

rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)


def load_eval_set(path: str) -> List[Dict[str, str]]:
    """从 JSON 加载评测集合，每条包含 id / question / reference_answer"""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data


def evaluate_answer(answer: str, reference: str, embed_model) -> Dict[str, float]:
    """
    使用 BGE-M3 语义相似度 + ROUGE-L F1，输出三个分数：
      - semantic: 语义相似度（-1~1，通常 0~1）
      - rougeL_f: 词面重叠的 F1（0~1）
      - final_score: 加权总分（这里设为 0.6 * semantic + 0.4 * rougeL_f）
    """
    # 1) 语义层面相似度
    ans_emb = embed_model.encode([answer], normalize_embeddings=True)[0]
    ref_emb = embed_model.encode([reference], normalize_embeddings=True)[0]
    semantic = float(ans_emb @ ref_emb)  # 单位向量点积 = 余弦相似度

    # 2) ROUGE-L F1
    r = rouge.score(reference, answer)
    rougeL_f = r["rougeL"].fmeasure  # 0~1

    # 3) 综合分数
    final_score = 0.6 * semantic + 0.4 * rougeL_f

    return {
        "semantic": semantic,
        "rougeL_f": rougeL_f,
        "final_score": final_score,
    }

###########################################################
# =============== 工具：从 DOCX 提取文本 ===================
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
    """简单按段落抽取文本，并过滤掉太短的段落"""
    doc = Document(path)
    paragraphs = []
    for para in doc.paragraphs:
        text = para.text.strip()
        if len(text.split()) > min_words:
            paragraphs.append(text)
    return paragraphs


def build_cluster_label(text_list: List[str], max_label_keywords: int = 3) -> str:
    """基于英文高频词自动为 cluster 生成一个关键词标签"""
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


def prepare_embeddings_and_clusters(
    docx_path: str,
    kmeans_cluster_num: int,
    embed_model: SentenceTransformer,
) -> Dict[str, Any]:
    """
    读取 DOCX -> 文本 -> BGE-M3 嵌入 -> 直接在高维空间做 KMeans 聚类 -> 生成聚类标签。
    不再使用 t-SNE。
    """
    # 1) 文本
    texts = extract_text_from_docx(docx_path, min_words=6)
    if not texts:
        raise ValueError("No valid texts extracted from DOCX.")

    # 2) 文本嵌入（高维）
    embeddings = embed_model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False
    )

    if embeddings.shape[0] < 3:
        raise ValueError("Too few embeddings for clustering.")

    # 3) KMeans 直接在高维向量空间聚类
    cluster_num = kmeans_cluster_num
    if len(embeddings) < cluster_num:
        cluster_num = max(2, len(embeddings) // 2)

    kmeans = KMeans(n_clusters=cluster_num, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)

    # 4) 聚类标签（关键词）
    cluster_to_texts = defaultdict(list)
    for text, cid in zip(texts, labels):
        cluster_to_texts[int(cid)].append(text)

    cluster_label_map = {}
    for cid in sorted(cluster_to_texts.keys()):
        label = build_cluster_label(cluster_to_texts[cid])
        cluster_label_map[cid] = label

    cluster_labels = np.array(
        [cluster_label_map[int(c)] for c in labels],
        dtype=object
    )

    return {
        "texts": np.array(texts, dtype=object),
        "embeddings": embeddings,
        "clusters": np.array(labels),
        "cluster_labels": cluster_labels,
    }

###########################################################
# =============== RAG：检索 & 调用 LLM ===================
###########################################################

def search_similar(
    query: str,
    embeddings: np.ndarray,
    texts: np.ndarray,
    clusters: np.ndarray,
    cluster_labels: np.ndarray,
    embed_model: SentenceTransformer,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """简单余弦相似度（点积）检索 top_k 段落"""
    q_emb = embed_model.encode([query], normalize_embeddings=True)[0]
    sims = embeddings @ q_emb
    idx = np.argsort(-sims)[:top_k]
    results = []
    for i in idx:
        results.append({
            "index": int(i),
            "text": str(texts[i]),
            "cluster": int(clusters[i]),
            "cluster_label": str(cluster_labels[i]),
            "score": float(sims[i]),
        })
    return results


def ask_llm(
    query: str,
    retrieved: List[Dict[str, Any]],
    llm_model: str,
    ollama_url: str = OLLAMA_URL,
    timeout: int = 600,
) -> str:
    """
    把检索到的段落和问题发给本地 LLM（通过 Ollama），让它生成回答。
    这里的 prompt 要求模型用 **英文** 回答，以方便和英文 reference 对比。
    """
    context_parts = []
    for i, r in enumerate(retrieved, 1):
        ctx = (
            f"[Doc {i} | cluster {r['cluster']} | {r['cluster_label']} | score={r['score']:.3f}]\n"
            f"{r['text']}\n"
        )
        context_parts.append(ctx)
    context = "\n".join(context_parts)

    prompt = f"""You are an assistant helping a student understand a course document.
The following passages were retrieved from the course materials and already grouped by semantic clusters:

{context}

User question:
\"\"\"{query}\"\"\"

Instructions:
1. Answer in **English** as clearly and concisely as possible.
2. Base your answer **only** on the provided passages. Do not hallucinate.
3. If the passages do not contain enough information, say clearly: "The answer cannot be determined from the provided passages."
4. Do not repeat the Doc/cluster metadata in your final answer; just give a natural language answer.

Now please give your answer in English:
"""

    resp = requests.post(
        f"{ollama_url}/api/generate",
        json={
            "model": llm_model,
            "prompt": prompt,
            "stream": False,
        },
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("response", "").strip()

###########################################################
# =============== 主流程：自动调 K + 评测 =================
###########################################################

def main():
    # 1) 读取评测集
    eval_set = load_eval_set(EVAL_SET_PATH)
    num_questions = len(eval_set)
    print(f"Loaded eval set: {num_questions} questions from {EVAL_SET_PATH}")

    # 2) 载入一个 BGE-M3，用于：
    #    - 文档嵌入
    #    - 查询嵌入
    #    - 评测时的语义相似度
    print("Loading BAAI/bge-m3 model (for doc/query embeddings and evaluation)...")
    embed_model = SentenceTransformer("BAAI/bge-m3")

    # 3) 准备 CSV 输出
    fieldnames = [
        "K",
        "llm_model",
        "num_questions",
        "avg_time_per_question",
        "avg_semantic",
        "avg_rougeL_f",
        "avg_final_score",
    ]
    write_header = not os.path.exists(OUTPUT_METRICS_CSV)
    csv_file = open(OUTPUT_METRICS_CSV, "a", newline="", encoding="utf-8-sig")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    if write_header:
        writer.writeheader()

    # 4) 外层循环：不同的聚类数量 K
    for K in K_RANGE:
        print(f"\n===== Evaluating for K = {K} =====")

        # 4.1 基于当前 K，准备 embeddings 和聚类信息（直接高维 KMeans）
        print(f"Preparing embeddings and clusters for K={K} ...")
        prep_data = prepare_embeddings_and_clusters(
            docx_path=DOCX_PATH,
            kmeans_cluster_num=K,
            embed_model=embed_model,
        )
        texts = prep_data["texts"]
        embeddings = prep_data["embeddings"]
        clusters = prep_data["clusters"]
        cluster_labels = prep_data["cluster_labels"]

        # 4.2 内层循环：不同 LLM 模型
        for model_name in LLM_MODELS:
            print(f"\n--- Evaluating LLM model: {model_name} ---")

            total_time = 0.0
            semantic_scores = []
            rougeL_scores = []
            final_scores = []

            # 遍历所有评测问题
            for item in eval_set:
                qid = item["id"]
                question = item["question"]
                reference = item["reference_answer"]

                start_t = time.time()

                # RAG 检索
                retrieved = search_similar(
                    query=question,
                    embeddings=embeddings,
                    texts=texts,
                    clusters=clusters,
                    cluster_labels=cluster_labels,
                    embed_model=embed_model,
                    top_k=TOP_K_RETRIEVE,
                )

                # 调用 LLM 生成答案
                answer = ask_llm(
                    query=question,
                    retrieved=retrieved,
                    llm_model=model_name,
                )

                end_t = time.time()
                elapsed = end_t - start_t
                total_time += elapsed

                # 自动评分
                metrics = evaluate_answer(answer, reference, embed_model)
                semantic_scores.append(metrics["semantic"])
                rougeL_scores.append(metrics["rougeL_f"])
                final_scores.append(metrics["final_score"])

                if PRINT_EACH_QUESTION:
                    print(
                        f"[K={K} | {model_name} | {qid}] "
                        f"time={elapsed:.2f}s, "
                        f"semantic={metrics['semantic']:.3f}, "
                        f"rougeL_f={metrics['rougeL_f']:.3f}, "
                        f"final={metrics['final_score']:.3f}"
                    )

            # 统计平均分和平均响应时间
            n = len(eval_set)
            avg_time = total_time / n if n > 0 else 0.0
            avg_semantic = float(np.mean(semantic_scores)) if semantic_scores else 0.0
            avg_rougeL = float(np.mean(rougeL_scores)) if rougeL_scores else 0.0
            avg_final = float(np.mean(final_scores)) if final_scores else 0.0

            # 写一行结果进 CSV
            row = {
                "K": K,
                "llm_model": model_name,
                "num_questions": n,
                "avg_time_per_question": avg_time,
                "avg_semantic": avg_semantic,
                "avg_rougeL_f": avg_rougeL,
                "avg_final_score": avg_final,
            }
            writer.writerow(row)
            csv_file.flush()

            print(
                f"==> Summary for K={K}, model={model_name}: "
                f"avg_time={avg_time:.2f}s, "
                f"avg_semantic={avg_semantic:.3f}, "
                f"avg_rougeL_f={avg_rougeL:.3f}, "
                f"avg_final_score={avg_final:.3f}"
            )

    csv_file.close()
    print(f"\nAll done. Metrics are saved to {OUTPUT_METRICS_CSV}")


if __name__ == "__main__":
    main()