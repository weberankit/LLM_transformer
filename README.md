# LLM Pipeline Visualizer — Backend Architecture

## 1. Imports & Setup

```python
import nest_asyncio
import uvicorn
import torch
...
nest_asyncio.apply()
```

### What each import does

* **nest_asyncio** — allows running async code inside Jupyter/Colab notebooks.
* **uvicorn** — the web server that runs FastAPI.
* **torch** — PyTorch, used to run the AI models.
* **nest_asyncio.apply()** — patches the event loop so it works correctly inside Colab.

---

## 2. FastAPI App

```python
app = FastAPI(title="LLM Pipeline Visualizer")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    ...
)
```

### Purpose

* Creates a web API server using FastAPI.
* **CORSMiddleware** allows any frontend or website to communicate with this backend without browser restrictions.

---

## 3. Models Dictionary

```python
MODELS = {
    "tinyllama": { "id": "TinyLlama/...", ... },
    "gemma3b":   { "id": "google/...", ... },
    "qwen":      { "id": "Qwen/...", ... },
    "smollm":    { "id": "HuggingFace/...", ... }
}
```

### Purpose

A lookup table containing all supported AI models.

Each entry contains:

* **key** — short internal name.
* **id** — Hugging Face model path.
* **label** — display name shown in the UI.
* **description** — short explanation of the model.

All models are instruction/chat tuned, meaning they understand user questions and generate conversational responses.

---

## 4. Model Loader

```python
def load_model(model_key: str):
    if model_key in loaded_models:
        return loaded_models[model_key]

    tokenizer = AutoTokenizer.from_pretrained(model_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        ...
    )

    model.eval()

    loaded_models[model_key] = (tokenizer, model)
```

### Purpose

Loads a model from Hugging Face and caches it for future requests.

### Components

#### Tokenizer

Converts:

```text
Hello world
```

into token IDs:

```text
[15496, 995]
```

and converts generated IDs back into text.

#### Model

The neural network responsible for generating responses.

#### Caching

```python
loaded_models[model_key]
```

Prevents reloading the same model repeatedly.

#### Inference Mode

```python
model.eval()
```

Disables training behavior and improves inference performance.

#### Memory Optimization

* Uses **bfloat16** on GPU.
* Uses **float32** on CPU.

This reduces memory consumption while maintaining quality.

---

## 5. API Routes

### Health Check

```python
@app.get("/")
```

Returns a simple status message indicating the backend is running.

### Available Models

```python
@app.get("/models")
```

Returns all supported models.

### Run Pipeline

```python
@app.post("/run")
```

Main endpoint responsible for executing the complete LLM pipeline.

---

# 6. Main Pipeline (`/run`)

The `/run` endpoint streams progress updates back to the frontend using **Server-Sent Events (SSE)**.

---

## Step 1 — Loading

```python
yield send("loading", {...})

tokenizer, model = load_model(req.model_key)

yield send("loading_done", {...})
```

### Purpose

* Loads the selected model.
* Measures loading time.
* Sends updates to the frontend.

---

## Step 2 — Tokenization

```python
messages = [
    {
        "role": "system",
        "content": "You are a helpful AI assistant."
    },
    {
        "role": "user",
        "content": req.prompt
    }
]

prompt_text = tokenizer.apply_chat_template(...)
```

### Purpose

Formats the user's prompt into a chat structure understood by the model.

The chat template automatically inserts special tokens such as:

```text
<|system|>
<|user|>
<|assistant|>
```

### Example

Input:

```text
Where is the best hiking trail?
```

Tokenized form:

```text
[1, 5765, 338, 1900, 298, ...]
```

The model only processes numbers, not raw text.

---

## Step 3 — Generation

```python
output_ids = model.generate(
    input_ids,
    max_new_tokens=80,
    temperature=0.7,
    top_p=0.9,
    repetition_penalty=1.2
)
```

### Purpose

Generates new tokens one at a time.

### Parameters

#### max_new_tokens

```python
max_new_tokens=80
```

Maximum number of generated tokens.

#### temperature

```python
temperature=0.7
```

Controls randomness.

* Lower → more deterministic.
* Higher → more creative.

#### top_p

```python
top_p=0.9
```

Restricts generation to the most probable token candidates.

#### repetition_penalty

```python
repetition_penalty=1.2
```

Discourages repetitive outputs.

---

## Step 4 — Decoding

```python
generated_text = tokenizer.decode(
    generated_ids,
    skip_special_tokens=True
)
```

### Purpose

Converts token IDs back into readable text.

Example:

```text
[15496, 995]
```

becomes:

```text
Hello world
```

### Special Tokens

```python
skip_special_tokens=True
```

Removes control tokens such as:

```text
<|assistant|>
<|endoftext|>
```

---

## Step 5 — Streaming with SSE

```python
return StreamingResponse(
    event_stream(),
    media_type="text/event-stream"
)
```

### Purpose

Streams updates to the frontend in real time.

Instead of waiting for the entire process to finish, the frontend receives progress events such as:

```text
loading
↓
tokenizing
↓
generating
↓
done
```

This enables live pipeline visualization.

---

## 7. Ngrok & Server Startup

```python
public_url = ngrok.connect(8000)

threading.Thread(
    target=start_server,
    daemon=True
).start()
```

### Ngrok

Creates a public URL for the local FastAPI server.

Example:

```text
https://abc123.ngrok-free.app
```

This allows the frontend to access a Colab-hosted backend.

### Background Thread

```python
threading.Thread(...)
```

Runs the FastAPI server in the background so the notebook remains interactive.

---

# Complete Request Flow

```text
User enters prompt
        ↓
Frontend sends POST /run
        ↓
Backend loads selected model
        ↓
Tokenizer converts text → token IDs
        ↓
Model generates new token IDs
        ↓
Tokenizer decodes IDs → text
        ↓
SSE streams progress updates
        ↓
Frontend visualizes each step
        ↓
Final response displayed
```

## Architecture Overview

```text
Frontend (HTML/CSS/JS)
          │
          ▼
      FastAPI
          │
          ▼
     Tokenizer
          │
          ▼
   Transformer Model
          │
          ▼
      Decoder
          │
          ▼
   Generated Output
          │
          ▼
     SSE Stream
          │
          ▼
Frontend Visualization
```
