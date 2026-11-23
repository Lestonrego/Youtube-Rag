
import helper as lch
import json
import time
from groq import RateLimitError, BadRequestError

video_urls = [
    "https://youtu.be/dcXqhMqhZUo?si=6OEFhK3yiAYT00TE",
    "https://youtu.be/_Pyi12dn4Kw?si=ZNVAEYuEWwdMWbLa",
    "https://youtu.be/nVhau51w6dM?si=pP01lRga_OrXK5qW",
    "https://youtu.be/GDQF4ea6FBs?si=Kow6qX_LBY2U8GziL"
]

TARGET_QUESTIONS = 20
BATCH_SIZE = 5

# Load existing dataset
with open("evaluation_dataset.json", "r", encoding="utf-8") as file:
    evaluation_data = json.load(file)


def save_dataset():
    with open("evaluation_dataset.json", "w", encoding="utf-8") as file:
        json.dump(evaluation_data, file, indent=4, ensure_ascii=False)


for video_url in video_urls:

    print("\nProcessing video:", video_url)

    existing_questions = []

    for item in evaluation_data:
        if item["video_url"] == video_url:
            existing_questions.append(item)

    missing = TARGET_QUESTIONS - len(existing_questions)

    print("Existing questions:", len(existing_questions))
    print("Missing questions:", max(0, missing))

    if missing <= 0:
        print("Target already reached. Skipping.")
        continue

    # Create database for this video
    db = lch.create_db_from_youtube_video_url(video_url)
    chunks = db["chunks"]

    if len(chunks) == 0:
        print("No transcript chunks found.")
        continue

    # Select chunks evenly across the transcript.
    # Chunks can be selected again if more questions are needed.
    selected_ids = []

    for i in range(missing):
        position = round(i * (len(chunks) - 1) / max(1, missing - 1))
        selected_ids.append(position)

    print("Selected chunks:", len(selected_ids))

    # Generate questions in batches
    for start in range(0, len(selected_ids), BATCH_SIZE):

        batch_ids = selected_ids[start:start + BATCH_SIZE]

        chunk_text = ""

        for chunk_id in batch_ids:
            chunk_text += f"""
Chunk ID: {chunk_id}
Content: {chunks[chunk_id]}
"""

        prompt = f"""
You are creating a golden evaluation dataset for a RAG application.

Generate EXACTLY {len(batch_ids)} different questions.

Generate ONE question for EACH supplied chunk.

{chunk_text}

Rules:
1. Every question must be answerable from its corresponding chunk.
2. Use only information present in the transcript.
3. Questions must be meaningful and specific.
4. Do not invent facts.
5. Use the exact chunk ID corresponding to each question.
6. Each question must have its own expected answer.
7. Avoid generic questions.
8. Do not repeat questions.
9. If a chunk is repeated, create a different question about a different detail.
10. Do not combine information from different chunks.

Return valid JSON in this format:

{{
    "questions": [
        {{
            "question": "Question here",
            "relevant_chunk_ids": [0],
            "expected_answer": "Answer here"
        }}
    ]
}}

Return JSON only.
"""

        result = None

        for attempt in range(5):

            try:
                response = lch.client.chat.completions.create(
                    model="openai/gpt-oss-20b",
                    messages=[
                        {"role": "user", "content": prompt}
                    ],
                    temperature=0,
                    response_format={"type": "json_object"}
                )

                result = json.loads(
                    response.choices[0].message.content
                )

                break

            except RateLimitError:
                wait_time = 60 * (attempt + 1)

                print("Rate limit reached.")
                print("Waiting", wait_time, "seconds...")
                time.sleep(wait_time)

            except (BadRequestError, json.JSONDecodeError, TypeError) as e:
                print("Generation failed:", e)
                print("Retry:", attempt + 1)
                time.sleep(5)

        if result is None:
            print("Skipping this batch.")
            continue

        added = 0

        for item in result.get("questions", []):

            question = item.get("question", "").strip()
            answer = item.get("expected_answer", "").strip()
            relevant_ids = item.get("relevant_chunk_ids", [])

            if not question or not answer:
                continue

            valid_ids = []

            for chunk_id in relevant_ids:
                if isinstance(chunk_id, int) and chunk_id in batch_ids:
                    valid_ids.append(chunk_id)

            if not valid_ids:
                continue

            # Check for duplicate questions within this video
            duplicate = False

            for old_item in evaluation_data:
                if old_item["video_url"] == video_url:
                    if old_item["question"].strip().lower() == question.lower():
                        duplicate = True
                        break

            if duplicate:
                print("Duplicate question skipped.")
                continue

            evaluation_data.append({
                "video_url": video_url,
                "question": question,
                "relevant_chunk_ids": valid_ids,
                "expected_answer": answer
            })

            added += 1

        save_dataset()

        current_count = sum(
            1 for item in evaluation_data
            if item["video_url"] == video_url
        )

        print("Questions added:", added)
        print("Current video question count:", current_count)

        time.sleep(5)

    print("Completed video:", video_url)


save_dataset()

print("\nFINAL DATASET COUNTS")

for video_url in video_urls:

    count = sum(
        1 for item in evaluation_data
        if item["video_url"] == video_url
    )

    print(video_url, ":", count, "questions")

print("\nTotal questions:", len(evaluation_data))
