import pandas as pd

from langchain_community.document_loaders import PyPDFLoader, TextLoader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma

# =====================================================
# STEP 1 — LOAD DOCUMENTS
# =====================================================

print("Loading documents...")

all_documents = []

# -----------------------------
# LOAD PDF
# -----------------------------

pdf_loader = PyPDFLoader("t20_history.pdf")
pdf_docs = pdf_loader.load()

all_documents.extend(pdf_docs)

# -----------------------------
# LOAD TXT FILE
# -----------------------------

text_loader = TextLoader("worldcup_notes.txt")
text_docs = text_loader.load()

all_documents.extend(text_docs)

# -----------------------------
# LOAD CSV FILE
# -----------------------------

csv_data = pd.read_csv("t20_teams.csv")

for _, row in csv_data.iterrows():

    text = f"""
    Team: {row['team']}
    Titles: {row['titles']}
    Captain: {row['captain']}
    """

    doc = Document(page_content=text)

    all_documents.append(doc)

print(f"Total loaded documents: {len(all_documents)}")

# =====================================================
# STEP 2 — SPLIT DOCUMENTS
# =====================================================

print("Splitting documents into chunks...")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)

split_docs = text_splitter.split_documents(all_documents)

print(f"Total chunks created: {len(split_docs)}")

# =====================================================
# STEP 3 — CREATE EMBEDDINGS
# =====================================================

print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# =====================================================
# STEP 4 — STORE IN CHROMA DB
# =====================================================

print("Creating Chroma vector database...")

vector_store = Chroma.from_documents(
    documents=split_docs, embedding=embedding_model, persist_directory="chroma_db"
)

print("Vector database created successfully!")

# =====================================================
# STEP 5 — QUESTION ANSWERING
# =====================================================

print("\n===== LOCAL RAG CHAT =====")

while True:

    question = input("\nAsk a question (or type 'exit'): ")

    if question.lower() == "exit":
        break

    # Similarity search with relevance scores
    results = vector_store.similarity_search_with_relevance_scores(question, k=3)

    print("\nTop Matching Results:\n")

    for index, (result, score) in enumerate(results, start=1):

        if score < 0.5:
            continue

        print(f"Result {index} (relevance: {score:.2f}):")
        print(result.page_content)
        print("-" * 50)
print("Goodbye!")
