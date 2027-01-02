import json
from pathlib import Path


def load_test_data(name: str):
    """Read tests/data/<name>.json, such as "sample_emails"."""
    path = Path(__file__).with_name("tests") / "data" / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8"))


def parse_email(email_input: dict) -> tuple[str, str, str, str]:
    """Parse an email input dictionary.

    Args:
        email_input (dict): Dictionary containing email fields:
            - author: Sender's name and email
            - to: Recipient's name and email
            - subject: Email subject line
            - email_thread: Full email content

    Returns:
        tuple[str, str, str, str]: Tuple containing:
            - author: Sender's name and email
            - to: Recipient's name and email
            - subject: Email subject line
            - email_thread: Full email content
    """
    return (
        email_input["author"],
        email_input["to"],
        email_input["subject"],
        email_input["email_thread"],
    )
