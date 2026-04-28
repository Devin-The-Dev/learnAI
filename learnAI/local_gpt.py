from transformers import pipeline
print("Loading the AI (this may take a minute the first time)...")

# 'text-generation' is the task.
# 'gpt2' is the name of the model we want to download.
#generator = pipeline('text-generation', model='gpt2')
# Try this if you have a decent GPU/RAM:
generator = pipeline('text-generation', model='google/gemma-2b')

# Give it a starting sentence (a "prompt")
prompt = "The future of artificial intelligence is"

# Generate 30 words based on the prompt
results = generator(prompt, max_length=50, num_return_sequences=1)

print("\n--- AI REPSONSE ---")
print(results[0]['generated_text'])