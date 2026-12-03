# CODING MODEL ONLY - granite-3b-code-instruct Setup - Sirf Coding, Bas Ye Chahiye

MODEL: IBM Granite 3B Code Instruct (`Apache 2.0` — FREE, paid nahi hai)
HF GGUF: `SanctumAI/granite-3b-code-instruct-GGUF` / `granite-3b-code-instruct.Q4_K_M.gguf` (`1.99 GB`)
*(Note: Verified public HF GGUF repo used in `services/coding_model_only.py`.)*
Ollama (Laptop): `granite-code:3b`

## STEP 1 - `requirements.txt` me ye rakho:
```txt
llama-cpp-python==0.3.9
huggingface_hub>=0.27.0
# Ollama mat daalo - Space pe daemon nahi chalega
```

## STEP 2 - Model download karo (Ek baar, har restart pe nahi):
```python
from huggingface_hub import hf_hub_download
import os

if not os.path.exists('/data/models/granite-3b-code-instruct.Q4_K_M.gguf'):
    hf_hub_download(
        repo_id='SanctumAI/granite-3b-code-instruct-GGUF',
        filename='granite-3b-code-instruct.Q4_K_M.gguf',
        local_dir='/data/models'
    )
else:
    print("Cache se - Download SKIP")
```

## STEP 3 - Load karo (CPU, 8 threads, 4096 ctx):
```python
from llama_cpp import Llama

llm = Llama(
    model_path='/data/models/granite-3b-code-instruct.Q4_K_M.gguf',
    n_ctx=4096,
    n_threads=8,
    n_batch=128,
    verbose=False
)
```

## STEP 4 - Code generate karo (Max 128 tokens):
```python
from services.coding_model_only import get_coding_model, generate_code

llm = get_coding_model()
print(generate_code(llm, "Express me hello world API banao, Node 20, sirf code"))
```

## PERFORMANCE:
- CPU pe: 1-2 tok/sec = 128 tokens = 60-80 sec
- GPU (ZeroGPU) pe: 30-50 tok/sec = 128 tokens = 3-5 sec
- Cache: Same prompt dobara -> `<5ms`

## ROUTER RULE:
Coding prompt aaye toh hi granite chalao. Normal / `hi` / greeting pe model mat chalao, template se `<1ms` me jawab do. Isse CPU bachega aur fast lagega.
