from llama_cpp import Llama

model_path = r'C:\models\Nemotron-3-Nano-4B-GGUF\Nemotron-3-Nano-4B-TurboQuant-Q4_K_M.gguf'

print("Loading model...")
llm = Llama(
    model_path=model_path,
    n_ctx=2048,  # Increased context
    n_threads=8,  # Adjust based on your CPU
    n_gpu_layers=0,  # Set to -1 if you have a GPU
    flash_attn=True,  # Enable Flash Attention
    verbose=False,
)
print("Model loaded successfully!\n")

# Test query
print("Question: What is 2+2?")
response = llm(
    "What is 2+2?",
    max_tokens=50,
    temperature=0.7,
    echo=False,
)
print(f"Answer: {response['choices'][0]['text'].strip()}\n")

# Another test
print("Question: Explain what a neural network is in one sentence.")
response = llm(
    "Explain what a neural network is in one sentence.",
    max_tokens=100,
    temperature=0.7,
    echo=False,
)
print(f"Answer: {response['choices'][0]['text'].strip()}")