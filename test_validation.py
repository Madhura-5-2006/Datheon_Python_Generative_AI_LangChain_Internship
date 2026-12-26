
from pydantic import ValidationError
from main import ResumeAnalysis

# Test 1: Valid JSON
valid_data = {
    "resume_summary": "B.Tech fresher with Python skills.",
    "key_strengths": ["Python", "SQL"],
    "missing_skills": ["Git", "Cloud"],
    "improvement_suggestions": ["Build more projects"]
}

# Test 2: Missing required field
invalid_data = {
    "resume_summary": "B.Tech fresher",
    "key_strengths": ["Python"],
    "missing_skills": ["Git"]
}

# Test 3: Wrong data type
wrong_type_data = {
    "resume_summary": "B.Tech fresher",
    "key_strengths": "Python",
    "missing_skills": ["Git"],
    "improvement_suggestions": ["Build projects"]
}

# Run tests
test_cases = [
    ("Valid Data", valid_data, True),
    ("Missing Field", invalid_data, False),
    ("Wrong Data Type", wrong_type_data, False)
]

for name, data, should_pass in test_cases:

    try:
        ResumeAnalysis.model_validate(data)

        if should_pass:
            print(f"PASS: {name}")
        else:
            print(f"FAIL: {name} was incorrectly accepted")

    except ValidationError:
        if not should_pass:
            print(f"PASS: {name} correctly rejected")
        else:
            print(f"FAIL: {name} was incorrectly rejected")
