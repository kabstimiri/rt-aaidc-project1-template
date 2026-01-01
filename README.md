
# RAG-Based AI Assistant – AAIDC Project 1 (Production Version)

## Overview

This project is a **production-ready Retrieval-Augmented Generation (RAG) AI assistant**
designed to answer questions **strictly from ingested publication data**.

The system loads a JSON file containing **multiple publications**, but **only one publication
is activated at runtime** using a configuration value in `.env`.

> ❗ The assistant **never answers from general world knowledge**.  
> All answers are derived **only from the selected publication via the retrieval tool**.

---

## Active Publication Configuration

The JSON dataset contains many publications.  
This project is configured to load **one publication at a time** using an environment variable.

### Currently Loaded Publication

- **Title:** *Building CLIP from Scratch: A Tutorial on Multi-Modal Learning*
- **Publication ID:** `57Nhu0gMyonV`

This is controlled via `.env`:

```env
PUBLICATION_ID=57Nhu0gMyonV
```

Only documents belonging to this publication ID are:
- Loaded
- Chunked
- Embedded
- Stored in the vector database
- Used by the `search_document` tool

If a question cannot be answered from this publication, the system responds:

```
I don't know
```

---

## Architecture Summary

This system follows a **tool-driven ReAct RAG architecture**:

```
User Question
   ↓
LLM (ReAct Agent)
   ↓
search_document tool (vector DB)
   ↓
Retrieved Publication Chunks
   ↓
LLM summarizes ONLY tool output
```

### Key Guarantees

- ✅ Tool-first reasoning
- ✅ No hallucinations
- ✅ No external knowledge
- ✅ Deterministic answers
- ✅ Production-safe behavior

---

## Core Components

### 1. Document Ingestion
- Loads publication JSON
- Filters by `PUBLICATION_ID`
- Extracts structured content
- Chunks text for retrieval

### 2. Vector Database
- Embeddings created per chunk
- Stored in ChromaDB
- Similarity-based retrieval only

### 3. Tool: `search_document`
- Sole source of factual truth
- Returns filtered publication context
- Enforced by system prompt

### 4. ReAct Agent
- Must call `search_document`
- Final answer is derived only from tool Observation
- If tool returns empty → `"I don't know"`

---

## Environment Configuration

Create a `.env` file:

```env
GROQ_API_KEY=your_key_here
PUBLICATION_ID=57Nhu0gMyonV
```

Optional tuning:
```env
MAX_CHUNKS=5
MAX_DISTANCE=1.8
```

---

## Running the Project

```bash
pip install -r requirements.txt
python src/app.py
```

Example questions that WILL work:
- What is CLIP?
- How does CLIP align images and text?
- What loss function does CLIP use?

Example questions that will return `"I don't know"`:
- What is the capital of India?
- Who invented transformers?

---

## Why This Is Production-Safe

| Risk | Mitigation |
|----|----|
| Hallucinations | Tool-only answers |
| Token explosion | Chunk limits |
| Wrong answers | Publication filtering |
| Knowledge leakage | No world knowledge |

---

## Intended Use

- Research assistants
- Internal knowledge bases
- Academic paper QA
- Controlled enterprise RAG systems

---

## License

Educational / Internal Use
