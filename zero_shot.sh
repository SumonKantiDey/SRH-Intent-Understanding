#!/bin/bash

# python -m zero_shot_llama \
#     --model_name "ai4bharat/Airavata" \
#     --output_file "Llama2_new.json" \
#     --log_file "Llama2_new.log" \
#     --max_tokens 200 \
#     --temperature 0.1

# python -m prompt_test \
#     --model_name "meta-llama/Meta-Llama-3-8B" \
#     --output_file "Llama2_test.json" \
#     --log_file "Llama2_test.log" \
#     --max_tokens 200 \
#     --temperature 0.1

# python -m llama_zero_shot_flat \
#     --model_name "meta-llama/Llama-2-7b-chat-hf" \
#     --output_file "Llama2_flat.json" \
#     --log_file "Llama2_flat.log" \
#     --max_tokens 200 \
#     --temperature 0.1


# python -m fast_zero_shot \
#     --model_name "meta-llama/Llama-2-7b-chat-hf" \
#     --output_file "Llama2_new.json" \
#     --log_file "Llama2_new.log" \
#     --max_tokens 200 \
#     --temperature 0.5

# python -m fast_zero_shot \
#     --model_name "ai4bharat/Airavata" \
#     --output_file "ai4bharat.json" \
#     --log_file "ai4bharat.log" \
#     --max_tokens 200 \
#     --temperature 0.5


# python -m llama_bharat \
#     --model_name "ai4bharat/Airavata" \
#     --output_file "ai4bharat.json" \
#     --log_file "ai4bharat.log" \
#     --max_tokens 64 \
#     --temperature 0.2


# python -m llama8b_instruct \
#     --model_name "meta-llama/Llama-3.1-8B-Instruct" \
#     --output_file "Llama-3.8B.json" \
#     --log_file "Llama-3.8B.log" \
#     --max_tokens 128 \
#     --temperature 0.1

# python -m llama8b_instruct \
#     --model_name "mistralai/Mistral-7B-Instruct-v0.1" \
#     --output_file "Mistral-7B.json" \
#     --log_file "Mistral-7B.log" \
#     --max_tokens 128 \
#     --temperature 0.1

# python -m aya8b \
#     --model_name "CohereForAI/aya-23-8B" \
#     --output_file "aya-23-8B.json" \
#     --log_file "aya-23-8B.log" \
#     --max_tokens 128 \
#     --temperature 0.1

# python -m llama8b_instruct \
#     --model_name "google/gemma-1.1-7b-it" \
#     --output_file "gemma.json" \
#     --log_file "gemma.log" \
#     --max_tokens 200 \
#     --temperature 0.0

python -m aryabhatta \
    --model_name "GenVRadmin/AryaBhatta-GemmaGenZ-Vikas-Merged" \
    --output_file "AryaBhatta.json" \
    --log_file "AryaBhatta.log" \
    --max_tokens 200 \
    --temperature 0.0