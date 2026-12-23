# 📄 PDF Chatbot — Retrieval-Augmented Generation

A Streamlit application that lets users upload a PDF and ask questions about its contents. It uses document extraction, text chunking, vector embeddings, semantic retrieval, and an LLM to generate context-grounded responses.

## Features

- Upload a PDF document through the Streamlit interface.
- Extract PDF text using LangChain's `PyPDFLoader`.
- Split extracted content into overlapping chunks.
- Generate embeddings with the `sentence-transformers/all-MiniLM-L6-v2` model.
- Index document chunks in a FAISS vector store.
- Retrieve the top three relevant chunks for a question.
- Generate an answer with the Groq-hosted `llama-3.1-8b-instant` model.
- Display retrieved source excerpts alongside the answer.
- Preserve conversation messages during the Streamlit session.

## Architecture

```mermaid
flowchart TD
    U[User uploads PDF] --> UI[Streamlit UI]
    UI --> LOAD[PyPDFLoader]
    LOAD --> SPLIT[Recursive Character Text Splitter]
    SPLIT --> EMB[Hugging Face Sentence Transformers]
    EMB --> FAISS[FAISS Vector Store]
    Q[User question] --> RET[Retriever: top k = 3]
    FAISS --> RET
    RET --> CTX[Relevant document chunks]
    CTX --> QA[LangChain RetrievalQA]
    Q --> QA
    QA --> LLM[Groq LLM: Llama 3.1 8B Instant]
    LLM --> A[Answer]
    CTX --> SRC[Source excerpts]
    A --> UI
    SRC --> UI
```

## Tech stack

| Area | Technology |
|---|---|
| Language | Python |
| User interface | Streamlit |
| LLM orchestration | LangChain |
| PDF loading | PyPDFLoader |
| Text splitting | RecursiveCharacterTextSplitter |
| Embeddings | Hugging Face Sentence Transformers |
| Vector store | FAISS |
| Generation | Groq API — Llama 3.1 8B Instant |
| Configuration | python-dotenv |

## Run locally

### 1. Clone the repository

```bash
git clone https://github.com/yash22332/Pdf_Chatbot.git
cd Pdf_Chatbot
```

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
source .venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Do not commit this file or expose your API key in source control.

### 5. Launch the application

```bash
streamlit run app.py
```

Streamlit prints the local URL (typically `http://localhost:8501`).

## How it works

1. The user uploads a PDF.
2. The application writes the uploaded file to a temporary local PDF path.
3. `PyPDFLoader` extracts its page content.
4. `RecursiveCharacterTextSplitter` divides the documents into chunks (currently 500 characters with 50 characters of overlap).
5. Hugging Face embeddings are generated and indexed in FAISS.
6. The retriever selects the three most relevant chunks for the user's question.
7. LangChain's RetrievalQA chain sends the question and retrieved context to the Groq model.
8. The UI displays the answer and source excerpts.

## Example use cases

- Asking questions about technical documentation
- Exploring research papers
- Finding information in policy documents
- Reviewing educational material
- Querying business reports

## Current implementation notes

- The current application code uses one uploaded PDF at a time per processing flow.
- The current implementation uses FAISS and Hugging Face embeddings; ChromaDB, OpenAI, and Gemini are not part of the active `app.py` pipeline.
- The answer prompt instructs the model to use the supplied context and say when the answer is not present.
- Source excerpts are displayed to help users inspect the retrieved material. They are not yet formal page-linked citations.
- The uploaded file is written to `temp.pdf`; production deployment should use isolated temporary storage and reliably clean up uploaded files.
- Add authentication, upload-size limits, robust error handling, and deployment configuration before exposing this application to untrusted users.

## Potential improvements

- Support multiple PDFs and document-level filtering.
- Add page-number citations and source highlighting.
- Avoid rebuilding the vector index on every question.
- Add OCR support for scanned documents.
- Add automated tests and CI.
- Improve temporary-file handling and upload validation.

## Author

**Yash Gupta**  
[GitHub](https://github.com/yash22332)

---
Built as a practical exploration of document question-answering with Retrieval-Augmented Generation.
