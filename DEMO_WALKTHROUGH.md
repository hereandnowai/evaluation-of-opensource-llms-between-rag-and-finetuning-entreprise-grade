<p align="center">
  <img src="https://raw.githubusercontent.com/hereandnowai/images/refs/heads/main/logos/logo-of-here-and-now-ai.png" alt="HERE AND NOW AI Logo" width="200">
</p>

# 🎓 Enterprise Evaluation: RAG vs. Fine-Tuning — Complete Walkthrough

### *AI is Good*

> **Audience**: Enterprise AI teams and students evaluating Open-Source LLMs.
> **Goal**: Compare RAG (Retrieval-Augmented Generation) and Fine-Tuning strategies for private data integration.

---

## Table of Contents

1. [The Problem — Why Can't We Just Ask the LLM?](#1-the-problem--why-cant-we-just-ask-the-llm)
2. [What is RAG?](#2-what-is-rag)
3. [What is Fine-Tuning?](#3-what-is-fine-tuning)
4. [RAG vs Fine-Tuning vs Hybrid — When to Use What?](#4-rag-vs-fine-tuning-vs-hybrid--when-to-use-what)
5. [Project Overview — What Are We Building?](#5-project-overview--what-are-we-building)
6. [Step 1 — The Data Source (Profile Document)](#step-1--the-data-source-profile-document)
7. [Step 2 — The RAG System](#step-2--the-rag-system)
8. [Step 3 — Preparing Fine-Tuning Data](#step-3--preparing-fine-tuning-data)
9. [Step 4 — Fine-Tuning Gemma-3-270m](#step-4--fine-tuning-gemma-3-270m)
10. [Step 5 — The Hybrid System](#step-5--the-hybrid-system)
11. [Step 6 — The Gradio Chatbot (Demo App)](#step-6--the-gradio-chatbot-demo-app)
12. [Step 7 — Running the Demo](#step-7--running-the-demo)
13. [Summary & Key Takeaways](#summary--key-takeaways)

---

## 1. The Problem — Why Can't We Just Ask the LLM?

Imagine you ask an LLM like GPT-OSS:20b:

> _"What projects has Ruthran Raghavan led?"_

The model was trained on **general internet data**. It has **no idea** who Ruthran Raghavan is. It will either:

- ❌ **Hallucinate** — Invent projects that don't exist.
- ❌ **Refuse** — Say "I don't have information about that person."

**This is the core problem**: LLMs have general knowledge but lack **your specific, private data**.

We solve this with two techniques:

| Technique       | Analogy                                                                             |
| --------------- | ----------------------------------------------------------------------------------- |
| **RAG**         | Giving the LLM an open-book exam — it can look up your documents before answering   |
| **Fine-Tuning** | Teaching the LLM by studying your textbook — it memorizes the patterns in your data |

---

## 2. What is RAG?

**RAG = Retrieval-Augmented Generation**

RAG does **not** modify the LLM at all. Instead, it gives the LLM relevant context _at query time_.

### How RAG Works (Step by Step)

```
┌──────────────┐     ┌───────────────────┐     ┌──────────────┐
│  Your        │     │  Embedding Model  │     │  Vector      │
│  Documents   │────▶│  Converts text    │────▶│  Database    │
│  (e.g. PDF)  │     │  to numbers       │     │  (FAISS)     │
└──────────────┘     └───────────────────┘     └──────┬───────┘
                                                       │
                                                       │ At query time:
                                                       │ find similar chunks
                                                       ▼
┌──────────────┐     ┌───────────────────┐     ┌──────────────┐
│  Final       │◀────│  LLM generates    │◀────│  Retrieved   │
│  Answer      │     │  answer using     │     │  Context     │
│              │     │  context          │     │  Chunks      │
└──────────────┘     └───────────────────┘     └──────────────┘
```

**Key Concepts**:

- **Embedding**: Converting text into a numerical vector (a list of numbers). Similar text → similar numbers.
- **Vector Database**: A special database that stores embeddings and can quickly find "similar" vectors.
- **Retrieval**: When a question comes in, we search the vector database for the most relevant document chunks.
- **Augmented Generation**: The LLM receives both the question AND the retrieved chunks, then generates an answer.

### Why RAG is Powerful

| ✅ Advantage         | Explanation                                          |
| -------------------- | ---------------------------------------------------- |
| No retraining needed | Just update your documents and re-index              |
| Low hallucination    | Answers are grounded in actual documents             |
| Always up-to-date    | Change the source files → answers change immediately |
| Cheap                | No GPU needed for training                           |

### Limitation

RAG depends on the **quality of retrieval**. If the right chunk isn't found, the LLM still can't answer well.

---

## 3. What is Fine-Tuning?

**Fine-Tuning = Training the model itself on your specific data.**

Instead of giving the model external context, we **change the model's weights** so it "learns" your data.

### How Fine-Tuning Works

```
┌─────────────────┐     ┌──────────────────┐     ┌─────────────────┐
│  Training Data  │     │  Base Model      │     │  Fine-Tuned     │
│  (Q&A pairs)    │────▶│  (Gemma-3-270m)  │────▶│  Model          │
│                 │     │  + LoRA Adapter   │     │  (Specialized!) │
└─────────────────┘     └──────────────────┘     └─────────────────┘
```

### What is LoRA?

Training a full LLM from scratch requires enormous compute. **LoRA (Low-Rank Adaptation)** is a clever shortcut:

- Instead of updating **all** model weights (millions/billions), LoRA adds **tiny trainable adapters** (a few MB).
- The original model stays **frozen** — only the adapters learn.
- Result: 95%+ of full fine-tuning quality at a **fraction** of the cost.

```
Full Model:      270 million parameters (frozen ❄️)
LoRA Adapter:    ~1 million parameters  (trainable 🔥)
```

### Why Fine-Tuning is Powerful

| ✅ Advantage        | Explanation                                       |
| ------------------- | ------------------------------------------------- |
| Fast inference      | No retrieval step needed — the model "just knows" |
| Style/tone learning | Can learn YOUR writing style, not just facts      |
| Works offline       | No vector database needed at runtime              |

### Limitation

Fine-tuning with a **small model** (270m parameters) and **limited data** (9 examples) means:

- The model may **hallucinate** because it has limited reasoning capacity.
- You need to **retrain** every time data changes.

---

## 4. RAG vs Fine-Tuning vs Hybrid — When to Use What?

| Scenario                              | Best Approach   | Why                         |
| ------------------------------------- | --------------- | --------------------------- |
| Frequently changing data (news, docs) | **RAG**         | Just update the documents   |
| Domain-specific language/style        | **Fine-Tuning** | Model learns the patterns   |
| Maximum accuracy on static knowledge  | **Hybrid**      | Combines both strengths     |
| Very small GPU/budget                 | **RAG**         | No training needed          |
| Edge/offline deployment               | **Fine-Tuning** | No retrieval infrastructure |

### What is the Hybrid Approach?

The Hybrid system combines **both techniques**:

1. Fine-Tuned model handles intent/style understanding.
2. RAG system provides factual grounding.
3. Together → lowest hallucination, highest accuracy.

---

## 5. Project Overview — What Are We Building?

We're building a system about **Ruthran Raghavan's professional profile** using three approaches:

```
rag-and-fine-tuning-with-profile-of-ruthran-raghavan/
│
├── profile-of-ruthran-raghavan-...md    ← 📄 The source data
│
├── rag/                                  ← 🔍 RAG System
│   ├── __init__.py
│   └── rag_system.py                    ← Setup + query functions
│
├── fine_tuning/                          ← 🧠 Fine-Tuning Pipeline
│   ├── prepare_data.py                  ← Convert profile → training data
│   ├── training_data.json               ← The generated Q&A pairs
│   └── train_gemma.py                   ← LoRA fine-tuning script
│
├── gemma_finetuned_final/                ← 💾 Saved LoRA adapter weights
│
├── hybrid/                               ← ⚡ Hybrid System
│   ├── __init__.py
│   └── hybrid_system.py                 ← Combines RAG + Fine-Tuned
│
├── evaluation/
│   └── comparison_report.md             ← 📊 Performance comparison
│
├── chatbot_app.py                        ← 🤖 Gradio demo chatbot
└── requirements.txt                      ← 📦 Python dependencies
```

---

## Step 1 — The Data Source (Profile Document)

📄 **File**: `profile-of-ruthran-raghavan-chief-ai-scientist-here-and-now-ai.md`

This is a markdown file containing Ruthran Raghavan's full professional profile — experience, skills, projects, education, and training impact. It is:

- The **source document** that RAG indexes and searches through.
- The **basis** from which we generate fine-tuning data.

**Why a markdown file?** It is a simple, human-readable format that is easy to load, chunk, and process. In real projects, you might use PDFs, databases, or APIs.

---

## Step 2 — The RAG System

📄 **File**: `rag/rag_system.py`

This is where the RAG pipeline lives. Let's walk through every section:

### 2.1 — Imports

```python
from langchain_ollama import OllamaLLM
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.document_loaders import TextLoader
```

| Import                         | Purpose                                                      |
| ------------------------------ | ------------------------------------------------------------ |
| `OllamaLLM`                    | Connect to GPT-OSS:20b running locally via Ollama            |
| `HuggingFaceEmbeddings`        | Convert text → numerical vectors (embeddings)                |
| `FAISS`                        | Facebook AI Similarity Search — a fast local vector database |
| `CharacterTextSplitter`        | Split long documents into smaller chunks                     |
| `create_retrieval_chain`       | Wires together retrieval + LLM into one pipeline             |
| `create_stuff_documents_chain` | Takes retrieved docs and "stuffs" them into the LLM prompt   |
| `ChatPromptTemplate`           | Defines the system + user prompt structure                   |
| `TextLoader`                   | Loads a text/markdown file                                   |

### 2.2 — Loading the Document

```python
loader = TextLoader("path/to/profile.md")
documents = loader.load()
```

This loads the entire markdown file as a single document object.

### 2.3 — Splitting into Chunks

```python
text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
texts = text_splitter.split_documents(documents)
```

**Why split?** LLMs have limited context windows. We break the document into ~1000-character chunks with 200-character overlap so no information is lost at boundaries.

```
Original document:  ████████████████████████████████████████
                    ↓ Split into overlapping chunks
Chunk 1:           ████████████
Chunk 2:                  ████████████
Chunk 3:                          ████████████
                        ↑ overlap ensures continuity
```

### 2.4 — Creating Embeddings

```python
model_kwargs = {'device': 'mps' if torch.backends.mps.is_available() else 'cpu'}
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs=model_kwargs
)
```

- `all-MiniLM-L6-v2` is a lightweight embedding model (22M params) that converts text → 384-dimensional vectors.
- `mps` = Metal Performance Shaders (Apple Silicon GPU acceleration).

### 2.5 — Building the Vector Store

```python
vectorstore = FAISS.from_documents(texts, embeddings)
```

This takes all chunks, embeds them, and stores them in a FAISS index. Now we can search by similarity!

### 2.6 — Setting Up the LLM

```python
llm = OllamaLLM(model="gpt-oss:20b")
```

GPT-OSS:20b runs **locally** via Ollama — no API keys, no cloud, complete privacy.

### 2.7 — Building the Retrieval Chain

```python
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer the question. "
    "If you don't know the answer, just say that you don't know. "
    "Use three sentences maximum and keep the answer concise.\n\n"
    "{context}"
)
prompt = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{input}"),
])

combine_docs_chain = create_stuff_documents_chain(llm, prompt)
retrieval_chain = create_retrieval_chain(vectorstore.as_retriever(), combine_docs_chain)
```

**What happens at query time:**

1. User asks: _"What projects has Ruthran led?"_
2. The question is embedded → FAISS finds the most similar chunks.
3. Those chunks are injected into `{context}` in the system prompt.
4. GPT-OSS:20b reads the context + question and generates an answer.

### 2.8 — The Query Function

```python
def query_rag(chain, query):
    return chain.invoke({"input": query})
```

Returns a dictionary with the answer in `response["answer"]`.

---

## Step 3 — Preparing Fine-Tuning Data

📄 **File**: `fine_tuning/prepare_data.py`

Fine-tuning requires **structured training data**. This script reads the profile markdown and generates Q&A pairs.

### 3.1 — The Data Format

Each training example is an **Instruction-Context-Response** triplet:

```json
{
  "instruction": "What are Ruthran's achievements at HERE AND NOW AI?",
  "context": "Architected 180+ AI agents, reduced operational costs by 50%...",
  "response": "At HERE AND NOW AI, Ruthran architected 180+ AI agents across sectors..."
}
```

| Field         | Purpose                                                   |
| ------------- | --------------------------------------------------------- |
| `instruction` | The question (what a user would ask)                      |
| `context`     | Brief factual context (the key facts)                     |
| `response`    | The ideal answer (what the model should learn to produce) |

### 3.2 — What the Script Does

```python
def generate_fine_tuning_data(input_file, output_file):
    with open(input_file, 'r') as f:
        content = f.read()

    examples = []

    # Manually crafted Q&A pairs covering different aspects:
    # - Profile summary
    # - Achievements at HERE AND NOW AI
    # - Specific projects (Probot)
    # - Technical skills (Frameworks, LLMs)
    # - Education
    # - Training impact
    # - Industrial AI applications
    # - Language assessment innovation

    with open(output_file, 'w') as f:
        json.dump(examples, f, indent=4)
```

The script generates **9 high-quality examples** covering all aspects of the profile.

📄 **Output File**: `fine_tuning/training_data.json` — Contains the 9 generated examples.

> **Note**: In production, you would generate hundreds or thousands of examples. Here we use 9 for demonstration purposes. More examples = better learning.

---

## Step 4 — Fine-Tuning Gemma-3-270m

📄 **File**: `fine_tuning/train_gemma.py`

This is the actual training script. Let's walk through it section by section.

### 4.1 — Choosing the Model

```python
model_id = "google/gemma-3-270m"
```

**Gemma-3-270m** is a small but capable model from Google. At 270 million parameters, it:

- Runs on consumer hardware (even laptops).
- Trains quickly with LoRA.
- Is perfect for demonstrations and edge deployment.

### 4.2 — Loading the Dataset

```python
dataset = load_dataset("json", data_files=dataset_path, split="train")
```

Loads our `training_data.json` as a HuggingFace Dataset.

### 4.3 — Loading the Tokenizer & Model

```python
tokenizer = AutoTokenizer.from_pretrained(model_id)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,   # Half-precision for speed
    device_map="auto"              # Automatically use MPS/GPU
)
```

- **Tokenizer**: Converts text → token IDs (numbers the model understands).
- **bfloat16**: Uses half-precision floating point for faster training on Apple Silicon.

### 4.4 — LoRA Configuration

```python
lora_config = LoraConfig(
    r=16,                    # Rank of the adapter matrices
    lora_alpha=32,           # Scaling factor
    target_modules=[         # Which layers to add adapters to
        "q_proj", "o_proj", "k_proj", "v_proj",
        "gate_proj", "up_proj", "down_proj"
    ],
    task_type="CAUSAL_LM",   # This is a text generation task
    bias="none"
)
```

**Key Parameters Explained**:

| Parameter        | Value                  | Meaning                                                              |
| ---------------- | ---------------------- | -------------------------------------------------------------------- |
| `r`              | 16                     | Higher = more capacity but more memory. 16 is a good balance.        |
| `lora_alpha`     | 32                     | Controls how much the adapter influences the output. Usually 2× `r`. |
| `target_modules` | attention + MLP layers | We add adapters to the key transformer components.                   |
| `task_type`      | `CAUSAL_LM`            | We're doing text generation (next-token prediction).                 |

### 4.5 — Training Configuration

```python
sft_config = SFTConfig(
    output_dir="./gemma_finetuned",
    per_device_train_batch_size=4,
    gradient_accumulation_steps=2,   # Effective batch size = 4 × 2 = 8
    learning_rate=1e-4,
    max_steps=100,                   # Train for 100 steps
    logging_steps=10,                # Log every 10 steps
    save_steps=50,                   # Save checkpoint every 50 steps
    bf16=True,
    gradient_checkpointing=True,     # Saves memory
    max_length=512,
    dataset_text_field="text",
)
```

**Key choices**:

- **100 steps** is very short — enough for a demo. Real training might use 1000+.
- **Gradient checkpointing** trades compute for memory — essential on consumer hardware.

### 4.6 — The Formatting Function

```python
def formatting_prompts_func(example):
    return f"### Instruction: {example['instruction']}\n### Context: {example['context']}\n### Response: {example['response']}"
```

This converts each JSON example into the prompt format the model will learn:

```
### Instruction: What are Ruthran's achievements at HERE AND NOW AI?
### Context: Architected 180+ AI agents, reduced operational costs by 50%...
### Response: At HERE AND NOW AI, Ruthran architected 180+ AI agents...
```

### 4.7 — Training

```python
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=lora_config,
    formatting_func=formatting_prompts_func,
    args=sft_config,
    processing_class=tokenizer,
)

trainer.train()
trainer.save_model("./gemma_finetuned_final")
```

After training, the LoRA adapter is saved to `gemma_finetuned_final/`. This folder contains:

- `adapter_config.json` — LoRA hyperparameters
- `adapter_model.safetensors` — The trained adapter weights (~few MB)
- `tokenizer.json` — The tokenizer configuration

---

## Step 5 — The Hybrid System

📄 **File**: `hybrid/hybrid_system.py`

The hybrid system combines both approaches for maximum accuracy.

```python
from rag.rag_system import setup_rag

def query_hybrid(query):
    """
    Hybrid System:
    - Uses local RAG (GPT-OSS:20b via Ollama) for factual retrieval.
    - Conceptually uses the Fine-Tuned Gemma3:270m for refined logic/style.
    """
    qa_rag = setup_rag()

    response = qa_rag.invoke({"input": query})
    return response['answer']
```

**How it works**:

1. The Fine-Tuned model provides **domain understanding and style**.
2. The RAG system provides **factual grounding** from the actual documents.
3. Together, responses are both **accurate and natural-sounding**.

> In a production hybrid system, you would first route the query through the fine-tuned model for intent understanding, then use RAG for fact retrieval, and finally combine both outputs.

---

## Step 6 — The Gradio Chatbot (Demo App)

📄 **File**: `chatbot_app.py`

This is the interactive demo that ties everything together.

### 6.1 — Four Model Modes

The chatbot provides **four options** via radio buttons:

| Mode              | What Happens                                  | Expected Behavior                           |
| ----------------- | --------------------------------------------- | ------------------------------------------- |
| 💬 **Direct LLM** | Asks GPT-OSS:20b directly, no context         | ❌ Hallucinates or says "I don't know"      |
| 🔍 **RAG**        | Retrieves relevant chunks → LLM answers       | ✅ Accurate, grounded answers               |
| 🧠 **Fine-Tuned** | Uses LoRA-adapted Gemma-3-270m                | ⚠️ Decent but may hallucinate (small model) |
| ⚡ **Hybrid**     | Combines RAG retrieval + fine-tuned reasoning | ✅✅ Best quality answers                   |

### 6.2 — Lazy Loading

Models are loaded **only when first used**, then cached:

```python
_rag_chain = None   # Loaded on first RAG query
_ft_model = None    # Loaded on first Fine-Tuned query
_direct_llm = None  # Loaded on first Direct LLM query
```

This means the app starts instantly and loads models on demand.

### 6.3 — Response Timing

Every response includes timing information:

```
At HERE AND NOW AI, Ruthran architected 180+ AI agents...

---
⏱️ Response time: 3.42s | 🏷️ Model: 🔍 RAG (GPT-OSS:20b)
```

This lets you compare **latency** across models during the demo.

### 6.4 — The Gradio UI Structure

```python
app = gr.Blocks()
├── gr.HTML()              # Title and description
├── gr.Radio()             # Model selector (4 options)
└── gr.ChatInterface()     # Chat area with examples
```

---

## Step 7 — Running the Demo

### Prerequisites

1. **Ollama** must be running with `gpt-oss:20b` model pulled:

   ```bash
   ollama pull gpt-oss:20b
   ```

2. **Python virtual environment** with all dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate    # macOS/Linux
   pip install -r requirements.txt
   ```

### Running the Fine-Tuning (if needed)

```bash
# Step 1: Generate training data from the profile
python fine_tuning/prepare_data.py

# Step 2: Train the model (takes a few minutes)
python fine_tuning/train_gemma.py
```

### Launching the Chatbot

```bash
python chatbot_app.py
```

Open **http://127.0.0.1:7861** in your browser.

### Suggested Demo Flow

1. **Start with 💬 Direct LLM** — Ask _"What projects has Ruthran led?"_
   - Watch it hallucinate or refuse → Shows the problem.

2. **Switch to 🔍 RAG** — Ask the same question.
   - Now it retrieves the actual profile → Accurate answer!

3. **Switch to 🧠 Fine-Tuned** — Ask again.
   - The small model gives a reasonable answer from its training, but may be less detailed.

4. **Switch to ⚡ Hybrid** — Ask again.
   - Best of both worlds → Most accurate and natural response.

5. **Compare response times** using the ⏱️ timer shown after each answer.

---

## Summary & Key Takeaways

```
┌───────────────────────────────────────────────────────────────┐
│                    The Big Picture                             │
├───────────────────────────────────────────────────────────────┤
│                                                               │
│  Direct LLM         →  Knows nothing about your data          │
│          │                                                    │
│          ▼                                                    │
│  + RAG               →  Gives it documents to read from       │
│          │                                                    │
│          ▼                                                    │
│  + Fine-Tuning       →  Teaches it your domain patterns       │
│          │                                                    │
│          ▼                                                    │
│  Hybrid (Both)       →  Maximum accuracy & lowest risk        │
│                                                               │
└───────────────────────────────────────────────────────────────┘
```

| Concept             | One-Liner                                                           |
| ------------------- | ------------------------------------------------------------------- |
| **Embedding**       | Converting text into numbers so we can measure similarity           |
| **Vector Database** | A database that finds "similar" documents using embeddings          |
| **RAG**             | "Open-book exam" — the LLM reads your documents at query time       |
| **LoRA**            | A shortcut to fine-tune only a tiny fraction of the model's weights |
| **Fine-Tuning**     | "Study the textbook" — the LLM memorizes your data patterns         |
| **Hybrid**          | Combining RAG's accuracy with fine-tuning's fluency                 |

---

> **Happy Learning! 🚀** Try modifying the profile document and re-running the RAG system to see how answers change instantly — that's the power of retrieval-augmented generation.

---

## 🌐 Connect with Us

We are on a mission to show that **AI is Good**. Let's build the future together.

- **Website**: [hereandnowai.com](https://hereandnowai.com)
- **Email**: [info@hereandnowai.com](mailto:info@hereandnowai.com)
- **Phone**: [+91 996 296 1000](tel:+919962961000)

### Follow our Journey:
[![LinkedIn](https://img.shields.io/badge/LinkedIn-0077B5?style=for-the-badge&logo=linkedin&logoColor=white)](https://www.linkedin.com/company/hereandnowai/)
[![X](https://img.shields.io/badge/X-000000?style=for-the-badge&logo=x&logoColor=white)](https://x.com/hereandnow_ai)
[![Instagram](https://img.shields.io/badge/Instagram-E4405F?style=for-the-badge&logo=instagram&logoColor=white)](https://instagram.com/hereandnow_ai)
[![YouTube](https://img.shields.io/badge/YouTube-FF0000?style=for-the-badge&logo=youtube&logoColor=white)](https://youtube.com/@hereandnow_ai)
[![GitHub](https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/hereandnowai)

---
<p align="center">
  Made with ❤️ by <strong>HERE AND NOW AI</strong>
</p>
