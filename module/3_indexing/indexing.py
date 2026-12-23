# =============================================================================
# IMPORTS
# =============================================================================
import json
import os
import httpx
import time
from dotenv import load_dotenv

# LlamaIndex core components
from llama_index.core import (
    VectorStoreIndex,    # Standard embedding-based index
    SummaryIndex,        # Full document storage, LLM-based relevance
    TreeIndex,           # Hierarchical summarization tree
    KeywordTableIndex,   # Inverted keyword index
    Document,            # Document wrapper with text + metadata
    Settings             # Global configuration
)
from llama_index.core.retrievers import QueryFusionRetriever
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.llms.openai import OpenAI

# =============================================================================
# SETUP: Load Environment Variables
# =============================================================================
load_dotenv()

# Set longer timeout for httpx (used by OpenAI client)
# Some index types make MANY LLM calls and need more time
os.environ["HTTPX_TIMEOUT"] = "300"  # 5 minutes
Settings.embed_model=OpenAIEmbedding(
    model=os.getenv("OPENAI_EMBEDDING_MODEL","text-embadding-3-small"),
    api_key=os.getenv("OPENAI_API_KEY"),
    timeout=120,
    max_retries=5
)
Settings.llm =OpenAI(
    model=os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini'),
    api_key=os.getenv('OPENAI_API_KEY'),
    timeout=300,
    max_retries=5
)

print("="*80)
print("MODULE 3: INDEXING STRATEGIES FOR RAG")
print("="*80)
print("\nThis demo compares 5 different indexing approaches:")
print("1. Vector Index - Semantic similarity search (MOST COMMON)")
print("2. Summary Index - Search through full documents with LLM")
print("3. Tree Index - Hierarchical retrieval (summaries → details)")
print("4. Keyword Table Index - Traditional keyword matching")
print("5. Hybrid Retrieval - Combine multiple strategies (PRODUCTION)")

print("\n" + "="*80)
print("Loading Support Tickets")
print("="*80)
with open("../../data/synthetic_tickets.json", 'r', encoding='utf-8') as f:
    tickets = json.load(f)
documents = []
for ticket in tickets:
    content = f"""Ticket ID: {ticket['ticket_id']}
    Title: {ticket['title']}
    Description: {ticket['description']}
    Resolution: {ticket['resolution']}
    Category: {ticket['category']}
    Priority: {ticket['priority']}"""
    doc=Document(
        text=content,
        metadata={
            'ticket_id': ticket['ticket_id'],
            'category': ticket['category'],
            'priority': ticket['priority'],
            'title': ticket['title']
        }
    )
    documents.append(doc)
print(f"✓ Loaded {len(documents)} support tickets")
# Test query - we'll use this across all index types
query = "How do I fix authentication issues after password reset?"
print(f"\nTest Query: '{query}'")

print("\n" + "="*80)
print("PART 1: Vector Index (Flat Index)")
print("="*80)

print("\nVector indexing embeds all chunks and retrieves by semantic similarity.")
print("✓ Simple and effective for most use cases")
print("✓ Fast similarity search with vector databases")
print("✗ No hierarchical structure")
print("✗ May return fragmented chunks\n")
vector_indexes = VectorStoreIndex.from_documents(documents)

vector_query_engine = vector_indexes.as_query_engine(similarity_top_k=3)
print(f"\nTest Query: '{query}'")
vector_response = vector_query_engine.query(query)
print("\nVector Index Results:")
print(f"Answer: {vector_response.response}\n")
print("Source Documents:")

print("Part 2 : Summary Indexing")
summary_indexes = SummaryIndex.from_documents(documents)
summary_query_engine = summary_indexes.as_query_engine(response_mode="tree_summarize")
print(f"\nTest Query: '{query}'")
summary_response = summary_query_engine.query(query)
print("\nSummary Index Results:")
print(f"Answer: {summary_response.response}\n")
print("Source Documents:")

print("Part 3 : Tree Indexing")
tree_documents=documents
tree_indexes = TreeIndex.from_documents(tree_documents, num_children=10)
tree_query_engine = tree_indexes.as_query_engine(child_branch_factor=2)
print("\nTree Index Results:")
print(f"\nTest Query: '{query}'")
tree_query_engine = tree_query_engine.query(query)
print("\nTree Index Results:")
print(f"Answer: {tree_query_engine.response}\n")
print("Source Documents:")
keyword_documents = documents
keyword_index = KeywordTableIndex.from_documents(keyword_documents)
# Show the extracted keyword table (inverted index)
keyword_table = keyword_index.index_struct.table
print(f"\n✓ Extracted {len(keyword_table)} unique keywords:")
for keyword, node_ids in sorted(keyword_table.items()):
    print(f"  '{keyword}' → {len(node_ids)} document(s)")

# Create query engine
keyword_query_engine = keyword_index.as_query_engine()

print("\n✓ Created keyword table index")
print(f"\nQuery: '{query}'")

# Query process:
# 1. Extract keywords from query (via LLM)
# 2. Look up documents in inverted index
# 3. Return documents containing query keywords
# 4. Synthesize answer from matched documents
keyword_response = keyword_query_engine.query(query)


print("\n" + "="*80)
print("PART 5: Hybrid Retrieval")
print("="*80)

print("\nHybrid retrieval combines multiple indexes for better results.")
print("- Typically combines vector (semantic) + keyword (exact match)")
print("✓ Best of both worlds - semantic + exact matching")
print("✓ More robust to query variations")
print("✓ Higher overall accuracy")
print("✗ Slower (multiple searches)")
print("✗ Requires result fusion logic\n")

print("✓ Using Vector + Keyword hybrid approach")
print(f"\nQuery: '{query}'")

vector_retriever = vector_indexes.as_retriever(similarity_top_k=3)
keyword_retriever = keyword_index.as_retriever()

# Reciprocal Rank Fusion (RRF): each doc scores sum(1 / (k + rank)) across the
# retrievers' ranked lists, so docs found by BOTH rise to the top. Ranks are
# used instead of raw scores, since cosine similarity and keyword scores
# are not on comparable scales.
hybrid_retriever = QueryFusionRetriever(
    [vector_retriever, keyword_retriever],
    mode="reciprocal_rerank",
    similarity_top_k=3,      # final number of fused results
    num_queries=1,           # 1 = no LLM query rewriting, just fuse
    use_async=False,
)
hybrid_nodes = hybrid_retriever.retrieve(query)


print("\nHybrid Retrieval Results (Reciprocal Rank Fusion):")
for i, node in enumerate(hybrid_nodes[:3], 1):
    print(f"\n{i}. {node.metadata.get('ticket_id', 'Unknown')}")
    if hasattr(node, 'score') and node.score:
        print(f"   Score: {node.score:.4f}")
    print(f"   {node.text[:150]}...")