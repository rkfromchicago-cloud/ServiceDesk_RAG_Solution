import json
import os

from dotenv import load_dotenv
import json

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_experimental.text_splitter import SemanticChunker
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import (  # Various splitting strategies
    RecursiveCharacterTextSplitter,  # Best general-purpose splitter
    CharacterTextSplitter,  # Simple split by character count
    MarkdownHeaderTextSplitter,  # Splits based on markdown headers
    HTMLHeaderTextSplitter  # Splits based on HTML tags
)

load_dotenv()

with open("../../data/synthetic_tickets.json", "r") as f:
    tickets = json.load(f)
    f.close()
print(f"Length of tickets", len(tickets))

print(f"====="*80)
print("Checking strategies")
documents=[]
for ticket in tickets:
    full_text = f"""
    Ticket ID: {ticket['ticket_id']}
    Title: {ticket['title']}
    Category: {ticket['category']}
    Priority: {ticket['priority']}
    Description: {ticket['description']}
    Resolution: {ticket['resolution']}
        """.strip()
    doc = Document(
        page_content = full_text,
        metadata = {
            'ticket_id': ticket['ticket_id'],  # For identifying results
            'category': ticket['category'],  # For category filtering
            'priority': ticket['priority']  # For priority filtering
        })
    documents.append(doc)

print(f"documents : {len(documents)}")
print(f"first document : {documents[0].page_content}")

print(f"======="*80)
print("1.fixed chunking")
print(f"======="*80)

fixed_splitter = CharacterTextSplitter(
    chunk_size=250,  # Maximum characters per chunk
    chunk_overlap=20,  # Characters to repeat between chunks (10% overlap)
    separator="\n"  # Prefer splitting on newlines when possible
)
fixed_chunks = fixed_splitter.split_documents(documents)
print(f"✓ Created {len(fixed_chunks)} chunks")
print(f"  Chunk size: 200 chars, Overlap: 20 chars")
print(f"  Sample chunk: {fixed_chunks[0]}")
print(f"======="*80)
print("2.Recursive chunking")
print(f"======="*80)

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300, chunk_overlap=50,
    separators=[
        "\n\n",  # 1st: Paragraph breaks (best split point)
        "\n",    # 2nd: Line breaks
        ". ",    # 3rd: Sentence boundaries
        " "      # 4th: Word boundaries (last resort for text)
    ]
)
recursive_chunks = recursive_splitter.split_documents(documents)
print(f"✓ Created {len(recursive_chunks)} chunks")
print(f"  Chunk size: 300 chars, Overlap: 50 chars")
print(f"  Sample chunk: {recursive_chunks[0]}")

embedding_model = OpenAIEmbeddings(
    model=os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
)

print(f"======="*80)
print("3.Semantic chunking")
print(f"======="*80)

semantic_input_docs = [
    Document(
        page_content=f"{t['description']} Resolution: {t['resolution']}",
        metadata={
            'ticket_id': t['ticket_id'],
            'title': t['title'],
            'category': t['category'],
            'priority': t['priority'],
        },
    )
    for t in tickets
]

# Each ticket has only ~6-9 sentences. A standard-deviation threshold is unreliable on
# so few distances, so use a percentile: split at the top 20% biggest topic shifts.
semantic_splitter = SemanticChunker(
    embeddings=embedding_model,
    breakpoint_threshold_type="percentile",
    breakpoint_threshold_amount=80,
)
print(f"documents to chunk : {len(semantic_input_docs)}")
print("Calling embeddings API (one request per ticket, takes several seconds)...", flush=True)

semantic_chunks = semantic_splitter.split_documents(semantic_input_docs)
print(f"\n✓ Created {len(semantic_chunks)} chunks from {len(semantic_input_docs)} tickets")
for chunk in semantic_chunks[:3]:
    print(f"  [{chunk.metadata['ticket_id']}] {chunk.page_content[:120]}...")
print("  Note: Semantic chunking results vary based on embedding model and threshold settings")

print("\n" + "="*80)
print("PART 2: Chroma Vector Store")
print("="*80)

query = "Authentication problems after password reset"

print("\nBuilding Chroma vector store...")
existing_store = Chroma(
    collection_name="support_tickets",
    persist_directory="./chroma_db"
)
existing_store.delete_collection()
chroma_store = Chroma.from_documents(
    documents=documents,              # Our LangChain Document objects
    embedding=embedding_model,       # OpenAI embeddings
    collection_name="support_tickets",# Like a "table" in a database
    persist_directory="./chroma_db"   # Save to disk for persistence
)
print("✓ Chroma store created and persisted")
print(f"\nSearching in Chroma: '{query}'")
chroma_results = chroma_store.similarity_search(query, k=3)
for i, doc in enumerate(chroma_results, 1):
    print(f"\n#{i}")
    print(f"Ticket: {doc.metadata['ticket_id']}")
    print(f"Category: {doc.metadata['category']}")
    print(f"description: {doc.page_content}")
