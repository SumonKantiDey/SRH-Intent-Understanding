import torch
import logging
import json
import os
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from utils import parse_arguments, save_result_incrementally, hierarchy
import time 

# Ensure CUDA is set for optimal execution
os.environ["CUDA_VISIBLE_DEVICES"] = "5"

# Parse arguments
args = parse_arguments()

# Configure logging
logging.basicConfig(filename=args.log_file, level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logging.info(args)

# Check CUDA availability
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"CUDA_VISIBLE_DEVICES: {os.getenv('CUDA_VISIBLE_DEVICES')}")
print(f"Active GPU: {torch.cuda.current_device()} - {torch.cuda.get_device_name(torch.cuda.current_device())}")

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_use_double_quant=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16
)

try:
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_name, 
        torch_dtype=torch.float16, 
        quantization_config=bnb_config, 
        device_map="auto"
    ).to(device)

    # Compile model with Torch 2.0 acceleration
    model = torch.compile(model)  

    print(f"{args.model_name} Model loaded successfully with quantization.")
    logging.info(f"{args.model_name} Model loaded successfully with quantization.")

except Exception as e:
    print(f"Error loading model: {str(e)}")
    exit()

def create_prompt(query): 
    """Generates a classification prompt for the query."""
    prompt = f"""
    You are an expert in Womens Health.
    Your task is to classify user queries into the correct Topic and Subtopic based on this hierarchy:

    {json.dumps(hierarchy, indent=4)}

    Query: "{query}"

    ### **Guidelines:**
    - **The Topic and Subtopic MUST be from the provided hierarchy and same style like hierarchy**
    - **DO NOT** generate explanations, extra text.
    - The Topic and Subtopic MUST be from the provided hierarchy.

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
            max_length=2048  # Reduced for speed optimization
        ).to(device)

        with torch.inference_mode():  # Disables gradient calculation for faster inference
            output = model.generate(
                **inputs,
                max_new_tokens=args.max_tokens, 
                temperature=args.temperature,
                do_sample=False
            )
        
        response = tokenizer.decode(output[0], skip_special_tokens=True)
        logging.info(response)
        # print("Response:", response)

        # Extract classification results
        lines = response.split("\n")
        classification = None 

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
    """Loads the dataset and shuffles it for unbiased processing."""
    df = pd.read_csv("final_amia_srh_data.csv")
    return df  # Process first 3 queries for quick benchmarking

if __name__ == "__main__": 
    data = load_data()
    
    results = []
    for index, row in data.iterrows():
        Index = row['Index']
        query = row['User Content']
        classification = classify_query(query)
        print(classification)
        save_result_incrementally(args.output_file, Index, query, classification)
        logging.info(f"{Index=}{query=}")
        print(f"{Index=}{query=}")
        time.sleep(1)
    torch.cuda.empty_cache()  # Frees up unused memory
