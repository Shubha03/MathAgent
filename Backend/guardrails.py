import re

def validate_input(query):
    allowed = [
        'solve', 'calculate', 'find', 'differentiate', 'integrate',
        'add', 'subtract', 'multiply', 'divide', 'root', 'square', 'average'
    ]
    if not any(a in query.lower() for a in allowed):
        raise ValueError("Only mathematics-related questions are allowed")
    return query


def sanitize_output(output):
    unsafe_words = ['password', 'api_key', 'apikey', 'token', 'ssn', 'creditcard', 'credit_card', 'secret', 'private']
    for word in unsafe_words:
        output = re.sub(word, '[REDACTED]', output, flags=re.IGNORECASE)
    if len(output) > 1500:
        output = output[:1500] + "\n[Truncated for safety]"
    return output
