from transformers import pipeline
import torch
import os
import json

# This finds the folder where your script is actually saved
script_dir = os.path.dirname(os.path.abspath(__file__))
history_path = os.path.join(script_dir, "chat_history.txt")
json_path = os.path.join(script_dir, "conversation_state.json")

# 1. Load the model
model_id = "Qwen/Qwen2.5-0.5B-Instruct"
pipe = pipeline("text-generation", model=model_id, device_map="auto")

# 2. Initialize the chat history with a "System" message
# This sets the "rules" for the AI's personality

messages = [
    {"role": "system", "content": "You are a helpful AI assistant who speaks clearly and concisely."}
    #{"role": "system", "content": "You are a Rhyme-Bot. CRITICAL RULE: Every single response MUST be a poem that rhymes. Do not speak in plain prose."}
]

print("--- AI CHAT STARTED (Type 'exit' to stop) ---")

while True:
    # 3. Get user input
    user_input = input("\nYou: ")
    if user_input.lower() in ["exit", "quit"]:
        break
    # 4. Add your message to the history
    messages.append({"role": "user", "content": user_input})

    # --- THE MEMORY LIMITER ---
    # We keep the System Message (message[0])
    # and only the last 4 exchanges (messages[-4:])
    # if len(messages) > 5:
    #     messages = [messages[0]] + messages[-4:]
    
    # print("\nAI is thinking...")
    #---------------------------

    # 5. Generate a response based on the whole history
    # The 'apply_chat_template' handles the special formatting Qwen needs
    print("\nAI is thinking...")
    response = pipe(messages, max_new_tokens=256, do_sample=True, temperature=0.9)

    # 6. Extract just the new text and add it to the history
    ai_text = response[0]['generated_text'][-1]['content']
    messages.append({"role": "assistant", "content": ai_text})

    print(f"AI: {ai_text}")

    # "a" stands for append
    with open(history_path, "a", encoding="utf-8") as f:
        f.write(f"User: {user_input}\n")
        f.write(f"AI: {ai_text}\n")
        f.write("-" * 20 + "\n") # Visual separator

    with open(json_path, "w") as f:
        json.dump(messages, f)