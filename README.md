# Interactive PDF Assistant

This repository now contains a secure, Streamlit-based PDF assistant that lets you upload one or more PDFs, build a local vector index, and ask questions grounded in the document content.

The pipeline is:
PyPDF2 → text chunking → Gemini embeddings → FAISS retrieval → Gemini answer generation

## Security notes

- Your API key stays local in a local `.env` file and is not committed.
- The repository includes a `.gitignore` that excludes `.env`, local vector indexes, and other runtime artifacts.
- The app uses the local `.env` file only at runtime and never writes secrets into source files.

## Setup

```bash
python -m venv venv
venv\Scripts\Activate.ps1        # Windows PowerShell
pip install -r requirements.txt
```

## Configure your API key

1. Get a Gemini API key from https://aistudio.google.com/app/apikey
2. Copy `.env.example` to `.env`
3. Add your real key:

```env
GOOGLE_API_KEY=your_actual_key_here
```

## Run the app

```bash
streamlit run app.py
```

## Usage

1. Upload one or more PDF files from the sidebar.
2. Click Submit & Process to build the local FAISS index.
3. Ask a question in the input box.
4. The answer appears below, grounded in the uploaded PDF content.

## Repository structure

```text
chatpdf/
├── app.py
├── list_models.py
├── requirements.txt
├── .env.example
├── .gitignore
├── .streamlit/
│   └── config.toml
└── faiss_index/   # created locally after processing PDFs
```
