
import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types
import chromadb
from pypdf import PdfReader


# ==========================================
# 1. PATHS AND API SETUP
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

ENV_FILE = PROJECT_ROOT / "Task_1_Resume_Analyzer" / ".env"
load_dotenv(ENV_FILE)

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)

BASE_DIR = Path(__file__).resolve().parent

DOCUMENTS_DIR = BASE_DIR / "documents"
VECTOR_DB_DIR = BASE_DIR / "vector_db"


# ==========================================
# 2. LOAD DOCUMENTS
# ==========================================

def load_documents():

    documents = []

    for file_path in DOCUMENTS_DIR.iterdir():

        text = ""

        if file_path.suffix.lower() == ".txt":

            text = file_path.read_text(
                encoding="utf-8"
            )

        elif file_path.suffix.lower() == ".pdf":

            reader = PdfReader(str(file_path))

            for page in reader.pages:
                text += page.extract_text() or ""

        else:
            continue

        if text.strip():

            documents.append({
                "filename": file_path.name,
                "content": text
            })

            print(f"Loaded: {file_path.name}")

    return documents


# ==========================================
# 3. SPLIT INTO CHUNKS
# ==========================================

def split_into_chunks(
    text,
    chunk_size=500,
    overlap=100
):

    words = text.split()
    chunks = []

    start = 0

    while start < len(words):

        end = start + chunk_size

        chunk = " ".join(words[start:end])

        if chunk.strip():
            chunks.append(chunk)

        start += chunk_size - overlap

    return chunks


# ==========================================
# 4. GENERATE DOCUMENT EMBEDDINGS
# ==========================================

def generate_embeddings(text_chunks):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=text_chunks,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_DOCUMENT",
            output_dimensionality=768
        )
    )

    return [
        item.values
        for item in response.embeddings
    ]


# ==========================================
# 5. STORE VECTORS IN CHROMADB
# ==========================================

def store_in_vector_db(
    text_chunks,
    embeddings,
    filenames
):

    chroma_client = chromadb.PersistentClient(
        path=str(VECTOR_DB_DIR)
    )

    collection = chroma_client.get_or_create_collection(
        name="document_collection",
        metadata={"hnsw:space": "cosine"}
    )

    ids = []
    metadatas = []

    for index, filename in enumerate(filenames):

        ids.append(f"{filename}_{index}")

        metadatas.append({
            "filename": filename,
            "chunk_number": index + 1
        })

    collection.upsert(
        ids=ids,
        documents=text_chunks,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("\nEmbeddings Generated:", len(embeddings))
    print("Vectors Stored:", collection.count())
    print("Embedding Dimensions:", len(embeddings[0]))

    return collection


# ==========================================
# 6. GENERATE QUESTION EMBEDDING
# ==========================================

def generate_query_embedding(question):

    response = client.models.embed_content(
        model="gemini-embedding-001",
        contents=question,
        config=types.EmbedContentConfig(
            task_type="RETRIEVAL_QUERY",
            output_dimensionality=768
        )
    )

    return response.embeddings[0].values


# ==========================================
# 7. RETRIEVE RELEVANT DOCUMENT CHUNKS
# ==========================================

def retrieve_relevant_chunks(
    question,
    collection
):

    query_embedding = generate_query_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(3, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    retrieved_documents = results["documents"][0]
    retrieved_metadata = results["metadatas"][0]

    print("\nRelevant Documents Retrieved:")

    for index, document in enumerate(retrieved_documents):

        filename = retrieved_metadata[index]["filename"]

        print(f"\nResult {index + 1}: {filename}")
        print(document[:200], "...")

    return retrieved_documents


# ==========================================
# 8. GENERATE ANSWER USING GEMINI
# ==========================================

def generate_answer(question, retrieved_documents):

    context = "\n\n".join(retrieved_documents)

    prompt = f"""
You are a helpful Document Question Answering Assistant.

Answer the question using ONLY the context provided below.

If the answer is not available in the context,
clearly say that the information is not available
in the uploaded document.

Do not invent facts.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt
    )

    return response.text


# ==========================================
# 9. MAIN PROGRAM
# ==========================================

def main():

    print("\n========== RAG DOCUMENT QA SYSTEM ==========")

    documents = load_documents()

    print("\nDocuments Found:", len(documents))

    if not documents:
        print("No documents found in documents folder!")
        return

    all_chunks = []
    filenames = []

    for document in documents:

        chunks = split_into_chunks(
            document["content"]
        )

        all_chunks.extend(chunks)

        filenames.extend(
            [document["filename"]] * len(chunks)
        )

    print("Total Chunks:", len(all_chunks))

    embeddings = generate_embeddings(all_chunks)

    collection = store_in_vector_db(
        all_chunks,
        embeddings,
        filenames
    )

    print("\nDOCUMENT INDEXING COMPLETED!")

    print("\n========== ASK QUESTIONS ==========")

    while True:

        question = input(
            "\nEnter your question (type 'exit' to stop): "
        ).strip()

        if question.lower() == "exit":
            print("Thank you for using RAG Document QA!")
            break

        if not question:
            print("Please enter a question.")
            continue

        retrieved_documents = retrieve_relevant_chunks(
            question,
            collection
        )

        answer = generate_answer(
            question,
            retrieved_documents
        )

        print("\n========== GENERATED ANSWER ==========")
        print(answer)


if __name__ == "__main__":

    main()
