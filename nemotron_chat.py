from llama_cpp import Llama

model_path = r'C:\models\Nemotron-3-Nano-4B-GGUF\Nemotron-3-Nano-4B-TurboQuant-Q4_K_M.gguf'

print("Loading Nemotron-3 model...")
llm = Llama(
    model_path=model_path,
    n_ctx=2048,
    n_threads=8,
    flash_attn=True,
    verbose=False,
)
print("Model ready! Type 'quit' to exit.\n")
print("=" * 50)

# System prompt to guide the model
system_prompt = "You are a helpful, friendly assistant. Provide clear and concise answers."

while True:
    user_input = input("\nYou: ")
    
    if user_input.lower() in ["quit", "exit", "q"]:
        print("Goodbye!")
        break
    
    # Format the prompt properly
    prompt = f"{system_prompt}\n\nUser: {user_input}\nAssistant:"
    
    response = llm(
        prompt,
        max_tokens=256,
        temperature=0.7,
        top_p=0.9,
        stop=["User:", "\n\n"],
        echo=False,
    )
    
    answer = response['choices'][0]['text'].strip()
    print(f"AI: {answer}")