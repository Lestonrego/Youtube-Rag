
import helper as lch
import json
import numpy as np

# Load golden dataset
with open("evaluation_dataset.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

# Group questions by video URL
video_questions = {}

for item in evaluation_data:
    video_url = item["video_url"]

    if video_url not in video_questions:
        video_questions[video_url] = []

    video_questions[video_url].append(item)


all_precision = []
all_recall = []
all_mrr = []

# Evaluate each video separately
for video_url, questions in video_questions.items():

    print("\n======================================")
    print("Evaluating video:", video_url)
    print("Number of questions:", len(questions))
    print("======================================")

    # Create FAISS database for this video
    db = lch.create_db_from_youtube_video_url(video_url)

    chunks = db["chunks"]
    index = db["index"]

    video_precision = []
    video_recall = []
    video_mrr = []

    for item in questions:

        question = item["question"]
        relevant_ids = item["relevant_chunk_ids"]

        # Convert question into embedding
        query_embedding = lch.model.encode([question])

        query_embedding = np.array(
            query_embedding,
            dtype="float32"
        )

        # FAISS retrieves top 20 candidates
        initial_k = min(20, index.ntotal)

        distances, indices = index.search(
            query_embedding,
            initial_k
        )

        # Prepare candidates for CrossEncoder
        pairs = []
        candidate_ids = []

        for chunk_id in indices[0]:

            if chunk_id == -1:
                continue

            pairs.append((question, chunks[chunk_id]))
            candidate_ids.append(int(chunk_id))

        # CrossEncoder reranking
        scores = lch.reranker.predict(pairs)

        ranked_results = []

        for i in range(len(candidate_ids)):
            ranked_results.append(
                (scores[i], candidate_ids[i])
            )

        ranked_results.sort(
            key=lambda x: x[0],
            reverse=True
        )

        # Select top 4 chunks
        retrieved_ids = []

        for score, chunk_id in ranked_results[:4]:
            retrieved_ids.append(chunk_id)

        # Calculate Precision@4
        relevant_retrieved = 0

        for chunk_id in retrieved_ids:
            if chunk_id in relevant_ids:
                relevant_retrieved += 1

        precision = relevant_retrieved / 4

        # Calculate Recall@4
        recall = relevant_retrieved / len(relevant_ids)

        # Calculate Reciprocal Rank
        reciprocal_rank = 0

        for rank, chunk_id in enumerate(retrieved_ids, start=1):

            if chunk_id in relevant_ids:
                reciprocal_rank = 1 / rank
                break

        video_precision.append(precision)
        video_recall.append(recall)
        video_mrr.append(reciprocal_rank)

        all_precision.append(precision)
        all_recall.append(recall)
        all_mrr.append(reciprocal_rank)

    # Per-video results
    print("\nVIDEO RESULTS")

    print(
        "Precision@4:",
        round(sum(video_precision) / len(video_precision), 3)
    )

    print(
        "Recall@4:",
        round(sum(video_recall) / len(video_recall), 3)
    )

    print(
        "MRR:",
        round(sum(video_mrr) / len(video_mrr), 3)
    )


# Overall evaluation
print("\n======================================")
print("FINAL OVERALL EVALUATION")
print("======================================")

print("Total videos:", len(video_questions))
print("Total questions:", len(all_precision))

print(
    "Average Precision@4:",
    round(sum(all_precision) / len(all_precision), 3)
)

print(
    "Average Recall@4:",
    round(sum(all_recall) / len(all_recall), 3)
)

print(
    "Mean Reciprocal Rank:",
    round(sum(all_mrr) / len(all_mrr), 3)
)
