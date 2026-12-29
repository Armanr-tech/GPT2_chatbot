import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"  
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

tokenizer.pad_token = tokenizer.eos_token

chat_history = """The following is a conversation with a helpful and friendly AI assistant.

User: Hello, who are you?
AI: I am an AI assistant. How can I help you today?
User: What is the capital of France?
AI: The capital of France is Paris.
"""

print("Chatbot initialized! Type 'quit' to exit.\n")

while True:
    user_input = input("User: ")
    if user_input.lower() == "quit":
        break
        
    chat_history += f"User: {user_input}\nAI:"

    inputs = tokenizer(chat_history, return_tensors="pt")
    input_length = inputs.input_ids.shape[1]

    with torch.no_grad():
        outputs = model.generate(
            inputs.input_ids,
            attention_mask=inputs.attention_mask,
            max_new_tokens=60,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.2,
            pad_token_id=tokenizer.eos_token_id,
            # Stop generating if it hits a newline (prevents it from writing the next "User:" turn)
            eos_token_id=tokenizer.encode("\n")[0],
        )

    new_tokens = outputs[0][input_length:]
    ai_response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    
    if "User:" in ai_response:
        ai_response = ai_response.split("User:")[0].strip()

    print(f"AI: {ai_response}\n")

    chat_history += f" {ai_response}\n"
