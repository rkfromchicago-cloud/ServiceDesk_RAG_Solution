import json
import os

from dotenv import load_dotenv
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings, OpenAI

load_dotenv()

with open('../../data/synthetic_tickets.json', 'r', encoding='utf-8') as f:
    tickets = json.load(f)
print(f"✓ Loaded {len(tickets)} support tickets")

with open('../../data/evaluation_queries.json', 'r', encoding='utf-8') as f:
    evaluation_queries = json.load(f)
print(f"✓ Loaded {len(evaluation_queries)} support tickets")

documents=[]

for ticket in tickets:
    content = f"""Ticket ID: {ticket['ticket_id']}
    Title: {ticket['title']}
    Category: {ticket['category']}
    Priority: {ticket['priority']}
    Description: {ticket['description']}
    Resolution: {ticket['resolution']}"""
    doc = Document(
        page_content=content,
        metadata = {
            'ticket_id': ticket['ticket_id'],
            'title': ticket['title'],
            'category': ticket['category']
        }
    )
    documents.append(doc)

embeddings = OpenAIEmbeddings(
    model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small'),
    request_timeout=30
)
openai_client = OpenAI(
    timeout = 30.0,
    max_retries = 2,
    api_key=os.getenv('OPENAI_CHAT_API_KEY')
)
chat_model = os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')
print("✓ OpenAI models initialized (30s timeout)")

# Test API connection
print("\nTesting OpenAI API connection...")
try:
    test_response = openai_client.chat.completions.create(
        model=chat_model,
        messages=[{"role": "user", "content": "Say 'OK'"}],
        max_tokens=5
    )
    print("✓ API connection successful")
except Exception as e:
    print(f"✗ API connection failed: {str(e)[:100]}")
    print("\nPlease check:")
    print("  1. OPENAI_API_KEY is set correctly in .env")
    print("  2. You have internet connectivity")
    print("  3. Your API key is valid and has credits")
    exit(1)

vector_store = Chroma.from_documents(
    documents=documents,
    embeddings = embeddings,
    collection_name="eval_supportdesk"
)