""" Episodic memory: Past Emails and what John decided, searched by meaning"""
import json 
import sys 
from pathlib import Path

from langchain_ollama import OllamaEmbeddings
from langgraph.store.memory import InMemoryStore

from user_profile import profile

NAMESPACE = ("email_assistant", profile["name"], "examples")
PAST_EMAILS = Path(__file__).with_name("memory") / profile["name"].lower() / "past_emails.json"

store = InMemoryStore(index={"embed": OllamaEmbeddings(model="nomic-embed-text"), "dims":768, "fields": ["text"]})

for number, past_email in enumerate(json.loads(PAST_EMAILS.read_text(encoding="utf-8"))):
    store.put(NAMESPACE, str(number), past_email)

def find_similar(text: str, limit: int = 2) -> list:
    """Find similar past emails based on closest in meaning to text, best match first."""
    matches = store.search(NAMESPACE, query=text, limit=limit)
    return matches

if __name__ == "__main__":
    if len(sys.argv) < 2:  # without a query there are no scores to print
        sys.exit('usage: python past_emails.py "text of an email"')
    results = find_similar(sys.argv[1])
    for match in results:
        print(f"{match.score:.2f}  {match.value['label']:<8} {match.value['text']}")