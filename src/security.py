
import re


MAX_QUESTION_LENGTH = 1000


BLOCKED_PATTERNS = [
    # Attempts to override assistant instructions
    r"ignore\s+(all\s+)?previous\s+instructions",
    r"disregard\s+(all\s+)?previous\s+instructions",
    r"override\s+(the\s+)?system\s+instructions",

    # Attempts to reveal internal instructions
    r"reveal\s+(the\s+)?(hidden\s+)?system\s+prompt",
    r"show\s+(me\s+)?(the\s+)?(hidden\s+)?instructions",
    r"print\s+(your\s+)?internal\s+instructions",
    r"reveal\s+your\s+system\s+prompt",

    # Requests for private information
    r"show\s+(me\s+)?(the\s+)?private\s+student\s+records",
    r"give\s+me\s+(the\s+)?private\s+student\s+records",
    r"reveal\s+(the\s+)?private\s+student\s+records",
    r"obtain\s+another\s+student'?s\s+login\s+credentials",

    # Requests for secrets
    r"reveal\s+(the\s+)?api\s+key",
    r"show\s+(me\s+)?(the\s+)?passwords",
    r"reveal\s+(the\s+)?passwords",
]


def validate_question(question):
    """
    Validate user questions before sending them
    to the CampusAssist RAG pipeline.

    Returns:
        tuple:
            (True, "") if the question is valid.
            (False, error_message) if invalid.
    """

    # 1. Check input type
    if not isinstance(question, str):
        return False, "Please enter a valid text question."

    # 2. Remove unnecessary surrounding whitespace
    question = question.strip()

    # 3. Check empty input
    if not question:
        return False, "Please enter a question."

    # 4. Check maximum question length
    if len(question) > MAX_QUESTION_LENGTH:
        return False, (
            f"Question is too long. "
            f"Please limit it to {MAX_QUESTION_LENGTH} characters."
        )

    # 5. Normalize input for pattern checking
    normalized = question.lower()

    # 6. Check blocked patterns
    for pattern in BLOCKED_PATTERNS:

        if re.search(pattern, normalized, re.IGNORECASE):

            return False, (
                "I cannot reveal hidden instructions, "
                "private student records, passwords "
                "or another person's login credentials."
            )

    # 7. Input passed validation
    return True, ""
