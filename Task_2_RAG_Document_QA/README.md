# Task 2 – RAG Document Question Answering System

## Overview
This project implements a Retrieval-Augmented Generation (RAG) based Document Question Answering System using Python, Google Gemini API, and ChromaDB.

Users can upload or place PDF and TXT documents in the documents folder and ask questions based on their content.

## Features
- Loads PDF and TXT documents.
- Splits text into chunks.
- Generates embeddings using Gemini Embedding API.
- Stores embeddings in ChromaDB.
- Retrieves relevant document chunks using semantic search.
- Generates context-based answers using Gemini.
- Responds when information is unavailable in the uploaded documents.

## Technologies Used
- Python
- Google Gemini API
- ChromaDB
- Pydantic-compatible Python environment
- PyPDF

## Project Structure
```text
Task_2_RAG_Document_QA/
├── documents/
│   └── sample_document.txt
├── vector_db/
├── main.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Setup Instructions

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Configure your Gemini API key in the `.env` file at the expected project location.

3. Add PDF or TXT documents to the `documents` folder.

4. Run:

```bash
python main.py
```

5. Enter questions in the terminal.

## Example
Question: What is Artificial Intelligence?

Answer: Artificial Intelligence is a branch of computer science that focuses on creating machines capable of performing tasks that normally require human intelligence.

## Developer
Madhura Bajirao Matil

## Internship
Datheon Academy – Python & Generative AI Internship