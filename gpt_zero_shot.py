import json
import os
import requests
import pandas as pd
import time
import openai

# OpenAI API key (ensure this is set securely)
API_KEY = ""

openai.api_key = API_KEY

# Output JSON file
output_json_file = "gpt4o_results.json"

# Hierarchical structure (9 topics, each with 4 subtopics)
hierarchy = {
    "Menstrual Health": [
        "Menstrual Cycle Information", 
        "Period Pain Management", 
        "Sanitary Products and Hygiene", 
        "Menstrual Flow"
    ], 
    "Contraception and Family Planning": [
        "Types of Contraceptives", 
        "Side Effects", 
        "Usage Guidance"
        "Effectiveness and Duration",
        "Family Planning Queries",
        "Sterilization"
    ],
    "Pregnancy and PNC": [
        "Abortion",
        "Miscarriage",
        "Antepartum",
        "Postpartum",
        "Infertility",
        "Pregnancy Information",
        "Breastfeeding"
    ],
    "Dietary Recommendations": [
        "Exercise and Fitness", 
        "Diet and Nutrition"
    ], 
    "HIV": [
        "Prevention", 
        "Symptoms and Early Detection", 
        "Treatment",
        "Stigma and Awareness"
    ],
    "Mental Health and Wellness": [
        "Safety Concerns", 
        "Stress Management"
    ],
    "Sexual and Vaginal Health": [
        "Sex-Related Queries", 
        "Vaginal Health and Discharge", 
        "STI/STD", 
        "UTI", 
        "Vaginal or Uterine Infections", 
        "Reproductive Anatomy"
    ],
    "PCOS or PCOD": [
        "Information", 
        "Symptoms", 
        "Management"
    ]
    # "Miscellaneous": [
    #     "Child health", 
    #     "Cultural, Religious, or Moral Norms", 
    #     "Marriage and Relationships", 
    #     "Misconceptions and Myths", 
    #     "Health Equity and Access", 
    #     "General Health Queries"
    # ]
}

def create_prompt(query):
    """Optimized prompt for GPT-4o."""
    prompt = f"""
    You are an intent detection system for Sexual and Reproductive Health (SRH). 
    Classify the following Hinglish (Romanized Hindi + English) query into **exactly ONE topic** and **ONE subtopic** from the intent hierarchy below.
    
    ### Intent Hierarchy:
    {json.dumps(hierarchy, indent=4)}

    **Query (Hinglish):** "{query}"

    **Output Format:** 
    "Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"
    
    ### Rules:
    1. Select ONLY ONE topic and ONE subtopic.
    2. The subtopic MUST belong to the selected topic.
    3. DO NOT generate any additional text, explanations, or code.
    4. Strictly follow the output format.
    """
    return prompt

def classify_with_gpt4o(question):
    """Classify a question using GPT-4o."""
    response_text = None
    prompt = create_prompt(question)
    
    try:
        response = openai.ChatCompletion.create(
            model="gpt-4o",
            messages=[
                {"role": "system", "content": "You are an SRH intent detection system assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.1
        )
        # print("response = ", response)
        response_text = response["choices"][0]["message"]["content"].strip()
    except Exception as e:
        print(f"Error processing API response: {e}")
        response_text = None

    return response_text

# Function to save results to JSON
def load_existing_results(output_file):
    """Loads existing classification results to avoid re-processing."""
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            print(f"Error loading existing results: {str(e)}")
            return []
    return []

def save_result_incrementally(output_file, Index, query, classification):
    existing_results = load_existing_results(output_file)
    if any(entry["Index"] == Index for entry in existing_results):
        print(f"Query already processed Index: {Index}")
        return

    existing_results.append({"Index": Index, "query": query, "classification": classification})
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(existing_results, f, indent=4, ensure_ascii=False)
        print(f"Saved classification for query: {query}")
    except Exception as e:
        print(f"Error saving result: {str(e)}")

# Load dataset
df = pd.read_csv("/Users/sumonkantidey/Desktop/CareLab/Myna_user_queries_nlp/result_post_process/final_amia_srh_data.csv")
df = df[df['Topic'] != 'Miscellaneous']
df = df.reset_index(drop=True)

# Process each query
for index, row in df.iterrows():
    Index = row['Index']
    query = row['User Content']
    result = classify_with_gpt4o(query)
    save_result_incrementally(output_json_file, Index, query, result)
    print(Index, query, result)
    time.sleep(1)  # Small delay to avoid rate limits