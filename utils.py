import json
import argparse
import logging
import os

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

# hierarchy = {
#     "Menstrual_Health": [
#         "Menstrual_Cycle_Information", 
#         "Period_Pain_Management", 
#         "Sanitary_Products_and_Hygiene", 
#         "Menstrual_Flow"
#     ], 
#     "Contraception_and_Family_Planning": [
#         "Types_of_Contraceptives", 
#         "Side_Effects", 
#         "Usage_Guidance",
#         "Effectiveness_and_Duration",
#         "Family_Planning_Queries",
#         "Sterilization"
#     ],
#     "Pregnancy_and_PNC": [
#         "Abortion",
#         "Miscarriage",
#         "Antepartum",
#         "Postpartum",
#         "Infertility",
#         "Pregnancy_Information",
#         "Breastfeeding"
#     ],
#     "Dietary_Recommendations": [
#         "Exercise_and_Fitness", 
#         "Diet_and_Nutrition"
#     ], 
#     "HIV": [
#         "Prevention", 
#         "Symptoms_and_Early_Detection", 
#         "Treatment",
#         "Stigma_and_Awareness"
#     ],
#     "Mental_Health_and_Wellness": [
#         "Safety_Concerns", 
#         "Stress_Management"
#     ],
#     "Sexual_and_Vaginal_Health": [
#         "Sex_Related_Queries", 
#         "Vaginal_Health_and_Discharge", 
#         "STI_STD", 
#         "UTI", 
#         "Vaginal_or_Uterine_Infections", 
#         "Reproductive_Anatomy"
#     ],
#     "PCOS_or_PCOD": [
#         "Information", 
#         "Symptoms", 
#         "Management"
#     ],
#     "Miscellaneous": [
#         "Child_Health", 
#         "Cultural_Religious_or_Moral_Norms", 
#         "Marriage_and_Relationships", 
#         "Misconceptions_and_Myths", 
#         "Health_Equity_and_Access", 
#         "General_Health_Queries"
#     ]
# }

def parse_arguments():
    """
    Parses command-line arguments for input/output file handling and model parameters.
    """
    parser = argparse.ArgumentParser(description="Zero-Shot Classification")

    # Add arguments
    parser.add_argument("--output_file", type=str, default="classification_results.json", help="Path to save classified results.")
    parser.add_argument("--log_file", type=str, default="log_file.log", help="Path to save logs.")
    parser.add_argument("--model_name", type=str, default="meta-llama/Llama-2-7b-chat-hf", help="Hugging Face model name.")
    parser.add_argument("--max_tokens", type=int, default=128, help="Maximum token length for model response.")
    parser.add_argument("--temperature", type=float, default=0.1, help="Temperature value")
    return parser.parse_args()

def load_existing_results(output_file):
    """Loads existing classification results to avoid re-processing."""
    if os.path.exists(output_file):
        try:
            with open(output_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception as e:
            logging.error(f"Error loading existing results: {str(e)}")
            return []
    return []

def save_result_incrementally(output_file, Index ,query, classification):
    existing_results = load_existing_results(output_file)
    # print("existing_results = ", existing_results)
    # existing_results = []

    # Check if query already exists in results (avoid duplicates)
    if any(entry["Index"] == Index for entry in existing_results):
        logging.info(f"Query already processed Index: {Index}")
        return  # Skip saving

    # Append new result
    existing_results.append({"Index": Index,"query": query, "classification": classification})

    # Write back to JSON file
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(existing_results, f, indent=4, ensure_ascii=False)
        logging.info(f"Saved classification for query: {query}")
    except Exception as e:
        logging.error(f"Error saving result: {str(e)}")
