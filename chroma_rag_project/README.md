# Beginner Friendly RAG Application (Python + Chroma)

This project shows how to build a simple Retrieval-Augmented Generation (RAG) system using Chroma as the vector store.

You will:
- Load data from:
  - CSV
  - PDF
  - TXT
- Convert text into embeddings using HuggingFace models
- Store embeddings in Chroma (local vector database)
- Ask questions from your local data

---

# STEP 1 — Create Virtual Environment

Windows:
python -m venv venv
venv\Scripts\activate

Mac/Linux:
python3 -m venv venv
source venv/bin/activate

---

# STEP 2 — Install Dependencies

pip install -r requirements.txt

---

# STEP 3 — Configure Environment

Rename `.env.example` to `.env` and update any required values.

---

# STEP 4 — Run Application

python app.py

---

# Example Questions

- Which team has won the T20 World Cup twice?
- Who captains India?
- When did Australia win their first T20 World Cup?
- Who won the first T20 World Cup?

---

# Project Structure

app.py                 -> Main RAG application
requirements.txt       -> Python dependencies
t20_history.pdf        -> Sample PDF data
worldcup_notes.txt     -> Sample text file
t20_teams.csv          -> Sample CSV data

---

# How RAG Works

1. Load files (PDF, TXT, CSV)
2. Split text into chunks
3. Convert chunks into embeddings using HuggingFace
4. Store embeddings in Chroma vector store
5. Search similar chunks for user questions
6. Return matching context

---

# Next Improvements

You can later add:
- OpenAI / Gemini LLM answers
- Streamlit UI
- Chat history
- Multiple PDFs
- Web upload support
