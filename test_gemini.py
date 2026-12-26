from dotenv import load_dotenv
from google import genai
import os

load_dotenv()

client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)

prompt = """
You are an AI Resume Analyzer.

Analyze this student profile:
Name: Rahul Patil
Skills: Python, Java, SQL
Education: B.Tech Computer Science
Experience: Fresher
Projects: Student Management System

Give:
1. Resume Summary
2. Key Strengths
3. Missing Skills
4. Improvement Suggestions
"""

response = client.models.generate_content(
    model="gemini-3.5-flash-lite",
    contents=prompt
)

print("GEMINI AI RESPONSE:")
print(response.text)