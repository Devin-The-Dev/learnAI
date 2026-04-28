from transformers import pipeline
import torch

print("Loading Qwen 2.5 (No login required)...")

# We use the 0.5B version because it's tiny and fast
model_id = "Qwen/Qwen2.5-0.5B-Instruct"

# Initialize the pipeline
generator = pipeline(
    "text-generation", 
    model=model_id, 
    torch_dtype=torch.float32, 
    device_map="auto"
)

# A prompt that gives the AI a specific task
prompt = "Explain why the sky is blue like you are a friendly robot."

# Generate the response
print("\nAI is thinking...")
results = generator(
    prompt, 
    max_new_tokens=100, 
    do_sample=True, 
    temperature=0.7,
    top_k=50
)

print("\n--- QWEN RESPONSE ---")
print(results[0]['generated_text'])