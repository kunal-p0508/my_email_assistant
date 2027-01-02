import json
from pathlib import Path


ROOT = Path(__file__).parent


def _load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_sample_emails() -> dict:
    """The demo emails that main() runs; the tests use them too."""
    return _load_json(ROOT / "data" / "sample_emails.json")


def load_test_data(name: str):
    """Read tests/data/<name>.json, such as "ignore_cases"."""
    return _load_json(ROOT / "tests" / "data" / f"{name}.json")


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
