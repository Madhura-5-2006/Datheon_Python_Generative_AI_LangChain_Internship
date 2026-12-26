# AI Resume Analyzer

An AI-powered Resume Analyzer built using Python, Google Gemini API, and Pydantic.

## Project Overview

This project analyzes resume text using Generative AI and produces structured JSON feedback. It identifies candidate strengths, missing skills, and improvement suggestions.

## Features

- Gemini AI integration
- Reusable prompt templates
- Structured JSON generation
- Pydantic data validation
- Error handling
- Batch processing of multiple resumes
- Automated validation tests

## Technologies Used

- Python
- Google Gemini API
- Pydantic
- python-dotenv
- JSON

## Project Structure

```text
Task_1_Resume_Analyzer/
├── main.py
├── prompts.py
├── test_validation.py
├── test_gemini.py
├── sample_resume.txt
├── test_resumes/
├── analyzed_resumes/
├── resume_analysis.json
├── README.md
├── .env
└── .gitignore
```

## Installation

1. Clone the repository.
2. Create and activate a Python virtual environment.
3. Install dependencies:

```bash
pip install google-genai python-dotenv pydantic
```

4. Create a `.env` file:

```text
GEMINI_API_KEY=your_api_key_here
```

## Run the Project

```bash
python main.py
```

## Run Validation Tests

```bash
python test_validation.py
```

## Output

The application generates structured JSON files containing:

- Resume Summary
- Key Strengths
- Missing Skills
- Improvement Suggestions

## Testing

- Valid JSON: Passed
- Missing required field: Rejected
- Incorrect data type: Rejected
- Batch processing: 5 sample resumes successfully analyzed

## Security

API keys are stored in `.env`. Never upload API keys or private resume information to GitHub.

## Internship Project

Developed as part of the Python + Generative AI & LangChain Internship at Datheon.