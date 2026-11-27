---
title: CareerPathAI
emoji: 🎓
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: "5.49.1"
python_version: "3.11"
app_file: app.py
pinned: false
---

# CareerPathAI

CareerPathAI is a Retrieval-Augmented Generation (RAG) assistant designed to help university students and aspiring technology professionals explore career paths, develop technical skills, improve their resumes and prepare for interviews. It uses an original collection of career guidance documents rather than relying on unrestricted language-model knowledge.

**Live demo:** [CareerPathAI on Hugging Face Spaces](https://huggingface.co/spaces/wikiahmd/careerpath-ai)

## Features

- Upload PDF, Word, plain text, Markdown and CSV documents.
- Index documents in a persistent ChromaDB collection, with SHA-256 content hashing to prevent duplicate ingestion.
- Retrieve relevant passages using semantic similarity and adjustable top-k and similarity settings.
- Generate concise, document-grounded answers with source filenames and locations using the Groq API.
- Refuse unsupported questions and filter banned words in both questions and answers.
- Use a conversational Gradio interface with suggested questions, basic follow-up awareness, a knowledge library and an expandable evidence panel.

## RAG architecture

```text
PDF / DOCX / TXT (or MD) / CSV
        |
Document loaders + source metadata
        |
Chunking (up to 800 characters, 100-character overlap)
        |
Sentence Transformer embeddings
        |
Persistent ChromaDB collection
        |
Top-k cosine similarity retrieval
        |
Retrieved context + system prompt -> Groq LLM
        |
Output banned-word filter + source citations
        |
Gradio chat interface
```

Incoming questions are also checked against `banned_words.txt` before retrieval. If no passage meets the similarity threshold, or the context does not support an answer, the assistant is designed to respond: “I don't know. I couldn't find the answer in the documents.” Greetings are handled separately.

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Application logic |
| PyPDF, python-docx, csv | Document loading |
| Sentence Transformers / all-MiniLM-L6-v2 | 384-dimensional text embeddings |
| ChromaDB | Persistent vector storage and retrieval |
| Groq API | Language model inference |
| Gradio 5.49.1 | Interactive web interface |
| Hugging Face Spaces / ZeroGPU | Application hosting and optional GPU query embeddings |

## Knowledge base

| Document | Content |
|---|---|
| `career_roadmap.pdf` | Four-week career development roadmap |
| `resume_portfolio.docx` | Resume, portfolio and application guidance |
| `interview_guide.txt` | Technical and behavioral interview preparation |
| `role_skills.csv` | Technology roles, skills and starter projects |

The bundled documents are indexed on startup. Source metadata records PDF pages, Word paragraphs or table rows, text lines and CSV rows, as appropriate.

## Configuration

| Setting | Value |
|---|---|
| Chunk size | Up to 800 characters; short source units may be smaller |
| Chunk overlap | 100 characters when splitting longer text |
| Default top-k | 4 |
| Default minimum cosine similarity | 0.35 |
| LLM temperature | 0.1 |
| Maximum output tokens | 350 |
| Model | Configurable via `GROQ_MODEL`; deployment example: `openai/gpt-oss-20b` |

## Project structure

```text
CareerPathAI/
├── app.py
├── requirements.txt
├── banned_words.txt
├── README.md
├── sample_docs/
│   ├── career_roadmap.pdf
│   ├── resume_portfolio.docx
│   ├── interview_guide.txt
│   └── role_skills.csv
└── chroma_db/             # Generated at runtime
```

## Local setup (Windows PowerShell)

Install Python 3.11, then open a terminal in the project folder.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install "gradio==5.49.1" "spaces==0.52.1"
$env:GROQ_API_KEY = "YOUR_API_KEY"
$env:GROQ_MODEL = "openai/gpt-oss-20b"
python app.py
```

Obtain an API key from [Groq Console](https://console.groq.com/keys). Replace the placeholder locally; never commit a real key. Open the local URL printed in the terminal (normally `http://localhost:7860`). First startup downloads the embedding model and indexes the sample documents. The local installation commands have not been independently runtime-tested.

## Deployment on Hugging Face Spaces

1. Create a Gradio Space and upload the application files and `sample_docs/` folder to the repository root.
2. Preserve the YAML configuration at the beginning of this README. Avoid conflicting Gradio pins in `requirements.txt`.
3. In Settings → Variables and secrets, add `GROQ_API_KEY` as a **secret** and `GROQ_MODEL` as a **variable** with the value `openai/gpt-oss-20b` (or another supported Groq model).
4. The revised app registers a ZeroGPU embedding function and falls back to CPU embeddings if GPU execution fails. Document ingestion and ChromaDB operations run on the CPU.
5. Restart the Space after changing settings and verify ingestion, retrieval and answer generation using the tests below.

## Example questions and validation

| Test | Expected behavior |
|---|---|
| What skills do I need to become a backend developer? | Retrieve career skills from the CSV and cite the source |
| What is the STAR method? | Retrieve interview guidance from the text file |
| What should my portfolio contain? | Retrieve guidance from the Word document |
| What should I do in week three of my career roadmap? | Retrieve roadmap information from the PDF |
| Who invented the telephone? | Decline an unsupported question |
| careerblocktest | Trigger the filter if this term is listed in `banned_words.txt` |
| Upload the same document twice | Report that it is already indexed without adding duplicate chunks |

These are expected behaviors, not a record of completed tests.

## Limitations and future improvements

- Answer quality depends on document coverage and retrieval accuracy; prompting and citation checks reduce but do not eliminate hallucinations.
- Scanned PDFs without selectable text require OCR, which is not implemented.
- The banned-word filter is a basic keyword mechanism, not a complete safety system.
- ChromaDB persists on the local filesystem, but hosted storage may be reset when a Space restarts or rebuilds.
- Groq rate limits, model availability and ZeroGPU quotas may affect response times.
- Future improvements include OCR, retrieval evaluation, more detailed career resources and stronger conversation memory.

## Privacy

Use only public or original non-confidential documents. Uploaded content may be visible to other users through the shared knowledge base, and retrieved passages are sent to Groq for answer generation. API keys must be stored in environment variables or Space Secrets, never in source code.

## Author

Wiqar Ahmed — RAG bootcamp project.
