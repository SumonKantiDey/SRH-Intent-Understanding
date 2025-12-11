import torch
import logging
import json
import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import parse_arguments, save_result_incrementally, hierarchy
import time 
os.environ["CUDA_VISIBLE_DEVICES"] = "4" 


# Check CUDA_VISIBLE_DEVICES
cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
print(f"CUDA_VISIBLE_DEVICES: {cuda_visible_devices}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Active GPU: {torch.cuda.current_device()} - {torch.cuda.get_device_name(torch.cuda.current_device())}")

# model_name = "Cognitive-Lab/LLama3-Gaja-Hindi-8B-v0.1"
# model_name="mistralai/Mistral-7B-Instruct-v0.1"
# model_name="CohereForAI/aya-23-8B"
# model_name = "sarvamai/OpenHathi-7B-Hi-v0.1-Base"
# model_name = "google/gemma-1.1-7b-it"

# model_name = "bigscience/bloomz-7b1"
model_name = "GenVRadmin/AryaBhatta-GemmaGenZ-Vikas-Merged"

try:
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.float16, device_map="auto")
    print(f"{model_name} Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    exit()

# def create_prompt(query): 
#     """Optimized for bigscience/bloomz-7b1 to ensure it selects ONE topic and ONE subtopic from the intent hierarchy."""
#     prompt = f"""
#     You are an intent detection system for Sexual and Reproductive Health (SRH).
#     Classify the following **Romanized Hindi mixed with English** query into **one topic and one subtopic** from the intent hierarchy below.

#     **Intent Hierarchy:**
#     {json.dumps(hierarchy, indent=4)}

#     **Query:** "{query}"

#     **Instructions:**
#     - Select exactly **one** topic from the hierarchy.
#     - Choose exactly **one** subtopic from the selected topic.
#     - Do **not** include explanations, extra text, or multiple options.
#     - Follow this format strictly:
#       "Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"
#     """
#     return prompt

# def create_prompt(query): 
#     """Optimized for meta-llama/Llama-3.1-8B-Instruct to ensure it selects ONE topic and ONE subtopic from the intent hierarchy."""
#     prompt = f"""
#     You are an intent detection system for Sexual and Reproductive Health (SRH).
#     The following query is in **Romanized Hindi mixed with English**.
#     Classify it into **exactly one topic and one subtopic** from the intent hierarchy below.

#     **Intent Hierarchy:**
#     {json.dumps(hierarchy, indent=4)}

#     **Query:** "{query}"

#     **Guidelines:**
#     - Select **only one** topic from the hierarchy.
#     - Choose **only one** subtopic from the selected topic.
#     - **No explanations, extra text, or multiple choices.**
#     - Ensure the output is in the exact format:
#       "Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"
#     """
#     return prompt

# def create_prompt(query):
#     """Optimized prompt with examples for meta-llama/Llama-3.1-8B-Instruct."""
#     prompt = f"""
#     You are an intent detection system for Sexual and Reproductive Health (SRH). 
#     Classify the following Hinglish (Romanized Hindi + English) query into **exactly ONE topic** and **ONE subtopic** from the intent hierarchy below.

#     **Intent Hierarchy:**
#     {json.dumps(hierarchy, indent=4)}

#     **Query (Hinglish):** "{query}"

#     **Output Format:** 
#     Topic: <selected_topic> 
#     Subtopic: <selected_subtopic_from_that_topic>
    
#     **Rules:**
#     1. Select ONLY ONE topic and ONE subtopic.
#     2. The subtopic MUST belong to the selected topic.
#     3. DO NOT generate any additional text, explanations, or code.
#     4. Strictly follow the output format.

#     **Important Notes:**
#     - Your response MUST strictly follow the output format.
#     -  Ensure that the subtopic is a valid child of the selected topic in the hierarchy.
#     """
#     return prompt

def create_prompt(query): 
    """Ensures LLM selects ONE topic first, then a subtopic ONLY from that topic's list, handling Hinglish queries."""
    prompt = f"""
    You are an intent detection system for Sexual and Reproductive Health (SRH).
    Your task is to classify the following **Romanized Hindi mixed with English** query into **exactly ONE topic** and **ONE subtopic** from the intent hierarchy below.

    **Intent Hierarchy:**
    {json.dumps(hierarchy, indent=4)}

    **Query (Hinglish):** "{query}"

    **Format:** 
    "Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"

    **Rules:**
    - Your response MUST strictly follow the output format.
    - DO NOT select multiple topics or subtopics.
    - The subtopic MUST belong to the selected topic.
    - NO extra text, NO explanations, NO additional formatting.

    ### Important Notes:
    - Ensure that the **subtopic** is a valid child of the selected topic in the hierarchy.
    - DO NOT mix topics and subtopics from different branches of the hierarchy.
    """
    return prompt

def classify_query(query):
    """Classifies a user query into a relevant topic and subtopic."""
    prompt = create_prompt(query)
    try:
        inputs = tokenizer(
            prompt, 
            return_tensors="pt",
            truncation=True,
            max_length=2048
        ).to(device)

        output = model.generate(
            **inputs,
            max_new_tokens=200,
            temperature=0.0,
            # top_p=0.9,
            do_sample=False,
            # pad_token_id=tokenizer.eos_token_id  # Explicitly set pad token
        )
        response = tokenizer.decode(output[0], skip_special_tokens=True)
        print("response = ", response)
        data = response.split("### Response:")[1]
        print("-------------------")
        try:
            data = response.split("### Response:")[1]
            if data: 
                data = data.replace("\n", " ")
        except:
            data = None
        print("-------------------")
        lines = response.split("\n")
        # print(lines)
        classification = None 

        # Process each line
        for line in lines:
            line = line.strip()
            print("line = ", line)
            if line == '"Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"':
                continue
            else:
                topic_index = line.find("Topic")
                subtopic_index = line.find("Subtopic")
                if topic_index != -1 and subtopic_index != -1:
                    classification = line[topic_index:]
        if classification == None: 
            classification = data
        print("classification = ", classification)

    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}

df = pd.read_csv("final_amia_srh_data.csv")
df = df[df['Topic'] != 'Miscellaneous']
df = df.reset_index(drop=True)
df = df[df['Index'] == 1]

for index, row in df.iterrows():
    Index = row['Index']
    query = row['User Content']
    print("Query = ", query)
    classification = classify_query(query)


