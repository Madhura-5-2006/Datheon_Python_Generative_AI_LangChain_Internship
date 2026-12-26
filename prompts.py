def get_resume_prompt(resume_text):

    prompt = f"""
    You are a professional AI Resume Analyzer.

    Analyze this resume:

    {resume_text}

    Return ONLY valid JSON with these exact fields:
    - resume_summary
    - key_strengths
    - missing_skills
    - improvement_suggestions

    The three list fields must contain strings.
    Do not add Markdown code fences.
    """

    return prompt