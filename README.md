# StudyMate AI — Advanced AI Learning Platform

A Flask + SQLite study assistant with retrieval-augmented generation (RAG), Gemini-powered tutoring, document ingestion, exam preparation, flashcards, mock tests, answer evaluation and conversation history.

## Features
- Add pasted notes and upload PDF, DOCX and TXT study material (15 MB limit).
- Text extraction, chunking and local SQLite knowledge library.
- TF-IDF retrieval with unigram/bigram matching and source snippets.
- Gemini-grounded Q&A, beginner-friendly explanations and summaries.
- 2-, 5- and 10-mark exam answers, quizzes, important revision questions, mock exams and flashcards.
- Answer evaluation against uploaded material (Gemini required).
- Recent tutor conversation history and a responsive dashboard.
- Offline fallback for basic retrieval when no Gemini key is configured.

## Requirements
- Python 3.10+
- A Google Gemini API key for generative features. Get one from Google AI Studio.

## Run on Windows PowerShell
```powershell
cd path\to\StudyMate_AI
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY"
python app.py
```
Open http://127.0.0.1:5000. Keep the terminal running. Do not paste your API key into frontend files or commit it to GitHub.

Without a key, document upload and retrieval still work; AI-generated exam content, flashcards and evaluation require Gemini. The app uses an offline extractive fallback for Q&A and summaries.

## Run tests
```powershell
python -m pytest -q
```

## API
- `GET /api/health` — server and Gemini configuration status.
- `POST /api/notes` — JSON `{ "title": "Module 1", "text": "..." }`.
- `POST /api/upload` — multipart form field `file` (PDF/DOCX/TXT).
- `GET /api/notes` — list library documents.
- `DELETE /api/notes` — clear documents and chunks.
- `POST /api/generate` — JSON `{ "task": "ask|explain|summary|quiz|exam2|exam5|exam10|important|mock|flashcards", "query": "...", "difficulty": "beginner", "subject": "..." }`.
- `POST /api/evaluate` — JSON `{ "question": "...", "answer": "...", "marks": 2|5|10 }`.
- `GET /api/history`, `DELETE /api/history` — conversation history.

## Architecture
Browser UI → Flask API → SQLite document/chunk store → TF-IDF retrieval → context-grounded prompt → Gemini API → answer with source snippets. Uploaded documents are stored as extracted text chunks, not retained as original files.

## Notes and limitations
- Retrieval is local TF-IDF, not neural embeddings/vector database. It is lightweight and suitable for a college demo; a future release can add sentence-transformer embeddings and FAISS/Chroma.
- Scanned/image-only PDFs are not OCR processed.
- Gemini responses can make mistakes. Verify exam answers against official class notes and your professor's syllabus.
- Configure a valid, currently supported Gemini model through `GEMINI_MODEL` if the default model is unavailable.
