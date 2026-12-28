# Task 4: Interactive AI Document Assistant

## Overview
An AI-powered document question-answering chatbot built using Streamlit, Google Gemini, and ChromaDB.

Users can upload PDF or TXT documents, process them, and ask questions. The chatbot retrieves relevant document content and generates answers using Google Gemini.

## Features
- Upload PDF and TXT documents.
- Extract text from uploaded documents.
- Split documents into chunks.
- Generate document embeddings using Gemini.
- Store and retrieve embeddings using ChromaDB.
- Ask questions through an interactive Streamlit chat interface.
- View relevant sources for generated answers.
- Respond when requested information is not available in the uploaded documents.

## Technologies Used
- Python
- Streamlit
- Google Gemini API
- ChromaDB
- PyPDF
- python-dotenv

## Project Structure
```text
Task_4_Streamlit_AI_Chatbot/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── documents/
└── vector_db/
```

## Setup Instructions

1. Clone the repository.
2. Navigate to the Task 4 folder.
3. Create and activate a Python virtual environment.
4. Install dependencies:

```bash
pip install -r requirements.txt
```

5. Configure your `GEMINI_API_KEY` in a `.env` file at the location expected by `app.py`. Never upload API keys to GitHub.

6. Start the application:

```bash
python -m streamlit run app.py
```

7. Open the local URL displayed in the terminal.

## How to Use
1. Upload a PDF or TXT document.
2. Click **Process Documents**.
3. Ask questions about the uploaded documents.
4. Read the generated answers.
5. Expand **View Sources** to inspect retrieved content.

## Testing
The chatbot was tested with:
- Questions whose answers were available in the uploaded document.
- Questions about AI applications.
- Questions about topics absent from the uploaded document.

The chatbot successfully returned document-based answers and indicated when information was unavailable.

## Author
Madhura Metil

## Internship
Datheon Academy – Python & Generative AI Internship
