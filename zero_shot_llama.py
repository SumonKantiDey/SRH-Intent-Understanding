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

def create_prompt(query): 
    prompt = f"""
    You are a classification system for Sexual and Reproductive Health (SRH). 
    Your task is to classify user queries into the correct category and subcategory based on this hierarchy:

    {json.dumps(hierarchy, indent=4)}

    Query: "{query}"

    ### **Guidelines:**
    - **The Topic and Subtopic MUST be from the provided hierarchy**
    - **DO NOT** generate explanations, extra text.

    Provide ONLY the topic and subtopic in the following format without extra text:
    "Topic: <topic_name> Subtopic: <subtopic_name>"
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
            max_length=4096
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
        print("response = ", response)

        # Extract classification results
        lines = response.split("\n")
        # print(lines)
        classification = None 

        # Process each line
        for line in lines:
            line = line.strip()
            if line == '"Topic: <topic_name> Subtopic: <subtopic_name>"':
                continue
            else:
                topic_index = line.find("Topic")
                subtopic_index = line.find("Subtopic")
                if topic_index != -1 and subtopic_index != -1:
                    classification = line[topic_index:-1]
        return classification

    except Exception as e:
        return {"error": f"Unexpected error: {str(e)}"}

# Load queries from JSON file
def load_data(): 
    df = pd.read_csv("final_amia_srh_data.csv")
    df = df.sample(frac=1, random_state=42)
    df = df.reset_index(drop=True)
    df = df[:3]
    return df 

if __name__ ==  "__main__": 
    data = load_data()
    for index, row in data.iterrows():
        Index = row['Index']
        query = row['User Content']
        classification = classify_query(query)
        print(classification)
        save_result_incrementally(args.output_file, Index, query, classification)
        logging.info(f"{Index=}{query=}")
        print(f"{Index=}{query=}")
        time.sleep(1)

