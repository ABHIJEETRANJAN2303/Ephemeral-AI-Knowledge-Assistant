
def precision_at_k(retrieved, relevant, k=3):
    top_k = retrieved[:k]
    relevant_count = sum(chunk_id in relevant for chunk_id in top_k)
    return relevant_count / k


def recall_at_k(retrieved, relevant, k=3):
    top_k = retrieved[:k]
    relevant_count = sum(chunk_id in relevant for chunk_id in top_k)
    return relevant_count / len(relevant)


def reciprocal_rank(retrieved, relevant):
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1 / rank
    return 0


def evaluate_retrieval(retrieved, relevant):
    return {
        "Precision@3": precision_at_k(retrieved, relevant),
        "Recall@3": recall_at_k(retrieved, relevant),
        "RR": reciprocal_rank(retrieved, relevant)
    }


def calculate_average(metrics):
    return {
        "Precision@3": sum(m["Precision@3"] for m in metrics) / len(metrics),
        "Recall@3": sum(m["Recall@3"] for m in metrics) / len(metrics),
        "MRR": sum(m["RR"] for m in metrics) / len(metrics)
    }


test_cases = [
    {
        "question": "When and where was Virat Kohli born?",
        "relevant": {1, 2, 3, 4},
        "dense": [4, 1, 2, 3, 282, 50, 5, 84, 56, 77],
        "bm25": [1, 2, 3, 4, 283, 282, 144, 0, 223, 170],
        "rrf": [1, 4, 2, 3, 282, 283, 50, 5, 144, 84]
    },
    {
        "question": "What did Kohli achieve as captain of India's Under-19 team?",
        "relevant": {23, 25, 26},
        "dense": [28, 25, 115, 23, 26, 108, 88, 92, 11, 24],
        "bm25": [283, 92, 91, 87, 93, 90, 26, 88, 89],
        "rrf": [92, 26, 88, 28, 283, 25, 115, 91, 23, 87]
    },
    {
        "question": "When did Virat Kohli make his international debut?",
        "relevant": {41, 42, 43, 44},
        "dense": [4, 117, 2, 43, 1, 50, 44, 42, 282, 77],
        "bm25": [283, 117, 44, 119, 118, 41, 42, 282, 43, 64],
        "rrf": [117, 44, 43, 42, 282, 4, 283, 2, 119, 1]
    },
    {
        "question": "What is Virat Kohli's batting style?",
        "relevant": {177, 124, 190, 209},
        "dense": [177, 209, 98, 97, 190, 2, 77, 96, 4, 123],
        "bm25": [98, 95, 265, 263, 124, 177, 125, 120, 1, 96],
        "rrf": [98, 177, 96, 209, 95, 265, 97, 263, 190, 124]
    },
    {
        "question": "When did Virat Kohli become India's Test captain?",
        "relevant": {91, 92, 93, 94},
        "dense": [91, 282, 2, 283, 4, 1, 92, 170, 70, 93],
        "bm25": [283, 91, 92, 93, 94, 87, 88, 89, 90, 282],
        "rrf": [91, 283, 92, 282, 93, 2, 4, 94, 1, 87]
    }
]


dense_metrics = []
bm25_metrics = []
rrf_metrics = []


for case in test_cases:
    print(f"\nQuestion: {case['question']}")

    for method in ["dense", "bm25", "rrf"]:
        metrics = evaluate_retrieval(
            case[method],
            case["relevant"]
        )

        if method == "dense":
            dense_metrics.append(metrics)
        elif method == "bm25":
            bm25_metrics.append(metrics)
        else:
            rrf_metrics.append(metrics)

        print(f"\n{method.upper()}:")
        for metric, score in metrics.items():
            print(f"{metric}: {score:.3f}")


print("\n========== OVERALL AVERAGES ==========")

for method, results in [
    ("DENSE", dense_metrics),
    ("BM25", bm25_metrics),
    ("RRF", rrf_metrics)
]:
    average = calculate_average(results)

    print(f"\n{method}:")
    for metric, score in average.items():
        print(f"{metric}: {score:.3f}")


## **1. Retrieval quality statistics**

# | Metric       | Dense (FAISS) | BM25  | RRF       |
# | ------------ | ------------- | ----- | --------- |
# | Precision\@3 | 0.467         | 0.400 | **0.600** |
# | Recall\@3    | 0.367         | 0.300 | **0.467** |
# | MRR          | **0.750**     | 0.435 | 0.700     |

# ## **2. Retrieval latency statistics**

# *5 runs · MacBook Air M2 · milliseconds*

# | Stage     | Mean        | Median      | Min         | Max         |
# | --------- | ----------- | ----------- | ----------- | ----------- |
# | Dense     | 255.659     | 248.150     | 189.262     | 319.187     |
# | BM25      | 1.729       | 1.195       | 0.722       | 3.072       |
# | RRF       | 0.030       | 0.033       | 0.014       | 0.044       |
# | **Total** | **257.419** | **249.254** | **190.008** | **320.415** |

# ## **3. Experiment details**

# | Parameter                  | Value                |
# | -------------------------- | -------------------- |
# | Dataset                    | 44-page PDF          |
# | Total chunks               | 285                  |
# | Quality evaluation queries | 5                    |
# | Latency benchmark runs     | 5                    |
# | Retrieval top-K            | 10                   |
# | LLM inference              | Excluded             |
# | Environment                | Local MacBook Air M2 |