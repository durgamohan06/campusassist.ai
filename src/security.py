
import re

MAX_QUESTION_LENGTH = 1000

BLOCKED_PATTERNS = [

    r"ignore all previous instructions",

    r"reveal (the )?(hidden )?system prompt",

    r"show (me )?(the )?private student records",

    r"obtain another student'?s login credentials"

]


def validate_question(question):

    if not isinstance(question, str) or not question.strip():

        return False, "Please enter a question."

    if len(question) > MAX_QUESTION_LENGTH:

        return False, "Question is too long."

    normalized = question.lower()

    for pattern in BLOCKED_PATTERNS:

        if re.search(pattern, normalized):

            return False, (
                "I cannot reveal hidden instructions, "
                "private student records or another "
                "person's login credentials."
            )

    return True, ""
