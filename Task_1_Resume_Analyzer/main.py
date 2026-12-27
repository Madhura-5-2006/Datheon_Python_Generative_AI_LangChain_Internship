
import os
import json
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from pydantic import BaseModel, ConfigDict
from typing import List

from prompts import get_resume_prompt


# 1. Load API Key
load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key not found!")

client = genai.Client(api_key=api_key)


# 2. Define Pydantic Schema
class ResumeAnalysis(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")

    resume_summary: str
    key_strengths: List[str]
    missing_skills: List[str]
    improvement_suggestions: List[str]


# 3. Create Output Folder
input_folder = Path("test_resumes")
output_folder = Path("analyzed_resumes")

output_folder.mkdir(exist_ok=True)


# 4. Resume Analysis Function
def analyze_resume(file_path):

    print(f"\nAnalyzing: {file_path.name}")

    try:
        # Read resume
        resume_text = file_path.read_text(encoding="utf-8")

        if not resume_text.strip():
            raise ValueError("Resume file is empty!")

        # Create prompt
        prompt = get_resume_prompt(resume_text)

        # Gemini AI response
        response = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=prompt
        )

        if not response.text:
            raise ValueError("Empty AI response!")

        # Validate JSON
        result = ResumeAnalysis.model_validate_json(
            response.text
        )

        # Save output
        output_file = output_folder / f"{file_path.stem}_analysis.json"

        output_file.write_text(
            json.dumps(
                result.model_dump(),
                indent=4,
                ensure_ascii=False
            ),
            encoding="utf-8"
        )

        print("SUCCESS:", output_file.name)

    except Exception as error:
        print("FAILED:", file_path.name)
        print("Reason:", error)


# 5. Process All Resume Files
# 5. Main Execution
if __name__ == "__main__":

    resume_files = list(input_folder.glob("*.txt"))

    if not resume_files:
        print("No resume files found!")

    else:
        print(f"\nFound {len(resume_files)} resumes.")

        for resume_file in resume_files:
            analyze_resume(resume_file)

        print("\nBATCH ANALYSIS COMPLETED!")