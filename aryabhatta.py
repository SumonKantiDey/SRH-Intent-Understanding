import torch
import logging
import json
import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from utils import parse_arguments, save_result_incrementally, hierarchy
import time 
os.environ["CUDA_VISIBLE_DEVICES"] = "4"

# Parse arguments
args = parse_arguments()

# Configure logging
logging.basicConfig(filename=args.log_file, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.info(args)

# Check CUDA_VISIBLE_DEVICES
cuda_visible_devices = os.getenv("CUDA_VISIBLE_DEVICES")
print(f"CUDA_VISIBLE_DEVICES: {cuda_visible_devices}")

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Active GPU: {torch.cuda.current_device()} - {torch.cuda.get_device_name(torch.cuda.current_device())}")

try:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=torch.float16, device_map="auto")
    print(f"{args.model_name} Model loaded successfully.")
    logging.info(f"{args.model_name} Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {str(e)}")
    exit()

# Used for Llama3, Mistral      
# def create_prompt(query):
#     """Optimized prompt with examples for meta-llama/Llama-3.1-8B-Instruct."""
#     prompt = f"""
#     You are an intent detection system for Sexual and Reproductive Health (SRH). 
#     Classify the following Hinglish (Romanized Hindi + English) query into **exactly ONE topic** and **ONE subtopic** from the intent hierarchy below.

#     **Intent Hierarchy:**
#     {json.dumps(hierarchy, indent=4)}

#     **Query (Hinglish):** "{query}"

#     **Output Format:** 
#     "Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"
    
#     **Rules:**
#     1. Select ONLY ONE topic and ONE subtopic.
#     2. The subtopic MUST belong to the selected topic.
#     3. DO NOT generate any additional text, explanations, or code.
#     4. Strictly follow the output format.

#     **Important Notes:**
#     - Your response MUST strictly follow the output format.
#     - If you generate more than one topic or subtopic, the response will be invalid.
#     - Do not include any extra words, sentences, or formatting beyond the required output.
#     """
#     return prompt


# Used for Gemma/AryaBhatta-GemmaGenZ-Vikas-Merged instruction fine tunned model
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

        # print(" ====== ",inputs["input_ids"].shape)
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_tokens, 
            temperature=args.temperature,
            do_sample=False
        )
        response = tokenizer.decode(output[0], skip_special_tokens=True)
        logging.info(response)
        # print("response = ", response)
        # Extract classification results
        
        try:
            data = response.split("### Response:")[1]
            if data: 
                data = data.replace("\n", " ")
        except: 
            data = None

        lines = response.split("\n")
        # print(lines)
        classification = None 

        # Process each line
        for line in lines:
            line = line.strip()
            # print("line = ", line)
            if line == '"Topic: <selected_topic> Subtopic: <selected_subtopic_from_that_topic>"':
                continue
            else:
                topic_index = line.find("Topic")
                subtopic_index = line.find("Subtopic")
                if topic_index != -1 and subtopic_index != -1:
                    classification = line[topic_index:]
        if classification == None: 
            classification = data
        return classification        

    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}

# Load queries from JSON file
def load_data(): 
    df = pd.read_csv("final_amia_srh_data.csv")
    df = df[df['Topic'] != 'Miscellaneous']
    df = df.reset_index(drop=True)
    return df 

if __name__ ==  "__main__": 
    data = load_data()
    for index, row in data.iterrows():
        Index = row['Index']
        query = row['User Content']
        classification = classify_query(query)
        print("classification = ",classification)
        save_result_incrementally(args.output_file, Index, query, classification)
        logging.info(f"{Index=}{query=}")
        print(f"{Index=}{query=}")
        time.sleep(1)

