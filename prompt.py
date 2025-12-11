import os
import json
import re
import time
import pandas as pd
from openai import OpenAI
from utils import load_existing_results,save_result_incrementally

# --------------------
# CONFIG
# --------------------
input_file = "data/hinglish/final_jmir_data/cleaned_data_for_jmir.xlsx" 
output_json_file = "output/llama3.3-70b.json"

MODEL = "meta-llama/llama-3.3-70b-instruct"  # Or any OpenRouter model
MAX_RETRIES = 2

# --------------------
# OPENROUTER CLIENT
# --------------------
client = OpenAI(
    base_url="",
    api_key=""
)

hierarchy = {
    "Contraception and Family Planning": [
        "Effectiveness and Duration",
        "Family Planning Queries",
        "Side Effects",
        "Sterilization",
        "Types of Contraceptives",
        "Usage Guidance"
    ],
    "Menstrual Health": [
        "Menstrual Cycle Information",
        "Menstrual Flow",
        "Period Pain Management",
        "Sanitary Products and Hygiene"
    ],
    "Pregnancy and PNC": [
        "Abortion",
        "Antepartum",
        "Breastfeeding",
        "Infertility",
        "Miscarriage",
        "Postpartum",
        "Pregnancy Information"
    ], 
    "Sexual and Vaginal Health": [
        "Sex-Related Queries",
        "Reproductive Anatomy",
        "STI/STD",
        "UTI",
        "Vaginal Health and Discharge",
        "Vaginal or Uterine Infections"
    ],
    "PCOS or PCOD": [
        "Information", 
        "Management", 
        "Symptoms"
    ],
    "HIV": [
        "Prevention",
        "Stigma and Awareness",
        "Symptoms and Early Detection",
        "Treatment"
    ],
    "Mental Health and Wellness": [
        "Information and Safety Concerns",
        "Stress Management"
    ],
    "Other": [
        "Child Health",
        "Cultural, Religious, or Moral Norms",
        "Diet and Nutrition",
        "Exercise and Fitness",
        "General Health Queries",
        "Health Equity and Access",
        "Marriage & Relationships",
        "Misconceptions and Myths"
    ]
}

def create_prompt(query: str) -> str:
    return f"""
Classify the following Hinglish (Romanized Hindi + English) query into exactly ONE topic and ONE subtopic from the intent hierarchy below.

### Intent Hierarchy:
{json.dumps(hierarchy, indent=4, ensure_ascii=False)}

**Query (Hinglish):** "{query}"

**Output Format:**
Return your answer inside a JSON code block like this:

```json
{{
  "Topic": "<selected_topic>",
  "Subtopic": "<selected_subtopic_from_that_topic>",
  "Confidence": <number between 0.0 and 1.0>,
  "Reason": "<short reason>"
}}
```
# Rules:
1. Select ONLY ONE topic and ONE subtopic.
2. The subtopic MUST belong to the selected topic.
3. Confidence MUST be a decimal number between 0.0 and 1.0.
4. Reason MUST be a short sentence (max 20 words).
5. Output MUST be valid JSON inside a JSON code block.

# Final instruction
Return just the json object in markdown format. Do not include any other text in the response.
""".strip()


def extract_json_from_markdown(output: str) -> dict:
    """
    Extract JSON from a markdown-formatted string.
    Works for both ```json ... ``` blocks and plain JSON text.
    """
    match = re.search(r"json\s*(\{.*?\})\s*", output, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(1))
        except json.JSONDecodeError:
            return {}
    else:
        try:
            return json.loads(output)
        except json.JSONDecodeError:
            return {}

# --------------------
# CLASSIFICATION WITH RETRIES
# --------------------
def classify_with_retry(question: str) -> str:
    prompt = create_prompt(question)
    # print("prompt = ",prompt)
    for attempt in range(MAX_RETRIES + 1):
        try:
            completion = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {"role": "system", "content": "You are an SRH intent classification system. Follow instructions exactly."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1
            )
            raw_output = completion.choices[0].message.content.strip()
            parsed = extract_json_from_markdown(raw_output)
            return {
                "Topic": parsed.get("Topic"),
                "Subtopic": parsed.get("Subtopic"),
                "Confidence": parsed.get("Confidence"),
                "Reason": parsed.get("Reason"),
                "Raw_Output": raw_output
            }

        except Exception as e:
            if attempt < MAX_RETRIES:
                wait_time = 1.5 * (attempt + 1)
                print(f"[Retry {attempt+1}] Error: {e} — retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            else:
                return {
                "Topic": None,
                "Subtopic": None,
                "Confidence": None,
                "Reason": None,
                "Raw_Output": f"[ERROR] {e}"
            }

def main():
    query = "Periods mein dard ho raha hai, kya karu?"
    classification = classify_with_retry(query)
    print(classification)
if __name__ == "__main__":
    main()