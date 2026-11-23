
import helper as lch
import json
import time
from groq import RateLimitError, BadRequestError

# Load golden dataset
with open("evaluation_dataset.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)

# Load previous results if available
try:
    with open("generation_results.json", "r", encoding="utf-8") as file:
        results = json.load(file)
except FileNotFoundError:
    results = []

processed = set()

for item in results:
    processed.add((item["video_url"], item["question"]))

# Group questions by video
video_questions = {}

for item in evaluation_data:
    video_url = item["video_url"]

    if video_url not in video_questions:
        video_questions[video_url] = []

    video_questions[video_url].append(item)


def save_results():
    with open("generation_results.json", "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)


for video_url, questions in video_questions.items():

    print("\nProcessing video:", video_url)

    # Create FAISS database once per video
    db = lch.create_db_from_youtube_video_url(video_url)

    for item in questions:

        question = item["question"]
        expected_answer = item["expected_answer"]

        if (video_url, question) in processed:
            continue

        print("\nQuestion:", question)

        # Generate answer using your existing RAG pipeline
        try:
            generated_answer = lch.get_response_from_query(
                db,
                question
            )

            if not generated_answer:
                print("Empty answer. Skipping.")
                continue

        except Exception as e:
            print("Answer generation failed:", e)
            continue

        print("Generated answer:", generated_answer)

        # Evaluate generated answer using an LLM judge
        judge_prompt = f"""
You are an expert evaluator assessing a RAG application.

Compare the generated answer with the expected answer.

Question:
{question}

Expected Answer:
{expected_answer}

Generated Answer:
{generated_answer}

Evaluate the generated answer using these three metrics.

1. Correctness:
Does the generated answer convey factually correct information
compared with the expected answer?

2. Relevance:
Does the generated answer directly answer the question?

3. Completeness:
Does the generated answer cover the important information
present in the expected answer?

Give each metric a score from 1 to 5.

Scoring:
1 = Very poor
2 = Poor
3 = Partially correct
4 = Good
5 = Excellent

Do not penalize the generated answer for using different wording
if the meaning is correct.

Return JSON only in this format:

{{
    "correctness": 1,
    "relevance": 1,
    "completeness": 1,
    "reason": "Brief explanation"
}}
"""

        evaluation = None

        for attempt in range(5):

            try:
                response = lch.client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {"role": "user", "content": judge_prompt}
                    ],
                    temperature=0,
                    response_format={"type": "json_object"}
                )

                evaluation = json.loads(
                    response.choices[0].message.content
                )

                break

            except RateLimitError:
                wait_time = 60 * (attempt + 1)
                print("Rate limit reached. Waiting", wait_time, "seconds...")
                time.sleep(wait_time)

            except (BadRequestError, json.JSONDecodeError, TypeError) as e:
                print("Evaluation failed:", e)
                time.sleep(5)

        if evaluation is None:
            print("Skipping evaluation.")
            continue

        # Validate scores
        try:
            correctness = int(evaluation["correctness"])
            relevance = int(evaluation["relevance"])
            completeness = int(evaluation["completeness"])

            if not all(1 <= score <= 5 for score in
                       [correctness, relevance, completeness]):
                print("Invalid scores. Skipping.")
                continue

        except (KeyError, ValueError, TypeError):
            print("Invalid evaluation response. Skipping.")
            continue

        results.append({
            "video_url": video_url,
            "question": question,
            "expected_answer": expected_answer,
            "generated_answer": generated_answer,
            "correctness": correctness,
            "relevance": relevance,
            "completeness": completeness,
            "reason": evaluation.get("reason", "")
        })

        processed.add((video_url, question))

        save_results()

        print("Correctness:", correctness)
        print("Relevance:", relevance)
        print("Completeness:", completeness)

        time.sleep(5)


# Calculate final metrics
if results:

    total = len(results)

    avg_correctness = sum(
        item["correctness"] for item in results
    ) / total

    avg_relevance = sum(
        item["relevance"] for item in results
    ) / total

    avg_completeness = sum(
        item["completeness"] for item in results
    ) / total

    print("\n========== GENERATION EVALUATION ==========")

    print("Total evaluated questions:", total)

    print("Average Correctness:",
          round(avg_correctness, 3), "/ 5")

    print("Average Relevance:",
          round(avg_relevance, 3), "/ 5")

    print("Average Completeness:",
          round(avg_completeness, 3), "/ 5")

    print("\nResults saved in generation_results.json")

else:
    print("No generation results available.")