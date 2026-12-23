# =============================================================================
# IMPORTS
# =============================================================================
import json
import numpy as np              # For numerical operations on embedding vectors
import os
from openai import OpenAI       # OpenAI API client for generating embeddings
from sklearn.metrics.pairwise import cosine_similarity  # Measure similarity between vectors
import matplotlib.pyplot as plt # For visualizing embeddings
from dotenv import load_dotenv  # Load environment variables from .env file

load_dotenv()

# =============================================================================
# INITIALIZE OPENAI CLIENT
# =============================================================================
print("Initializing OpenAI client...")
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
embedding_model = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
embedding_dimentions=1536;

print(f"embedding model: {embedding_model}")
print(f"embedding dimentions: {embedding_dimentions}")

print("Loading Synthetic tickets json")

# Resolve data/ folder relative to the project root (two levels up from this file)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TICKETS_PATH = os.path.join(PROJECT_ROOT, "data", "synthetic_tickets.json")


def load_tickets(path=TICKETS_PATH):
    """Load tickets from a JSON file and return the parsed data."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

tickets = load_tickets()

print(f"Loaded {len(tickets)} tickets from {TICKETS_PATH}")
# Display sample ticket - understand what we're working with
print("\n" + "="*80)
print("SAMPLE TICKET:")
print("="*80)
sample = tickets[0]
print(f"ID: {sample['ticket_id']}")
print(f"Title: {sample['title']}")
print(f"Description: {sample['description'][:200]}...")
print(f"Category: {sample['category']}")
print(f"Priority: {sample['priority']}")

ticket_text =[f"{ticket['ticket_id']} . {ticket['title']} . {ticket['description']}"
              for ticket in tickets]
print(json.dumps(ticket_text, indent=2))

print("Generating embeddings for tickets")
response = client.embeddings.create(input=ticket_text, model=embedding_model)
embeddings = np.array([data.embedding for data in response.data])
print(f"✓ Generated embeddings with shape: {embeddings.shape}")
print(f"  ({len(tickets)} tickets × {embedding_dimentions} dimensions)")
print(embeddings[:5, :5])  # first 5 tickets, first 5 dimensions

print("\n" + "="*80)
print("PART 2: Computing Similarity Scores")
print("="*80)

# Create a search query - this is what a user might type
query = "Users can't login after changing password"
print(f"\nSearch Query: '{query}'")
query_response=client.embeddings.create(input=query, model=embedding_model)
query_embeddings = np.array([data.embedding for data in query_response.data])
print(f"Query embedding shape: {query_embeddings.shape}")  # (1, 1536)

similarities = cosine_similarity(query_embeddings, embeddings)[0]  # shape: (n_tickets,)
print(f"Cosine Similarity score: {similarities}")
print("\n" + "="*80)
print(f"Cosine Similarity min: {similarities.min()} Cosine Similarity max: {similarities.max()}")
print(f"Rank: {similarities.argsort()[-1:]}")
print("\n" + "="*80)
top_k=5
top_similarities = np.argsort(similarities)[::-1][:top_k]
print(f"\nTop {top_k} most similar tickets to query: '{query}'")
print("-" * 80)
for rank, idx in enumerate(top_similarities, 1):
    ticket = tickets[idx]
    score = similarities[idx]

    print(f"\n#{rank} - Similarity: {score:.4f}")
    print(f"Ticket ID: {ticket['ticket_id']}")
    print(f"Title: {ticket['title']}")
    print(f"Category: {ticket['category']} | Priority: {ticket['priority']}")
    print(f"Description: {ticket['description'][:150]}...")

print("\n" + "="*80)
print("PART 4: Visualizing Similarity Relationships")
print("="*80)

print("\nEmbeddings capture semantic relationships through similarity scores.")
print("Let's visualize these relationships using exact similarity measurements.\n")

# Create similarity heatmap for top tickets
print("Creating similarity heatmap...")
# Select top matches and a few random others for comparison
# This lets us see: high-similarity pairs vs. unrelated pairs
selected_indices = list(top_similarities[:5]) + list(np.random.choice(
    [i for i in range(len(tickets)) if i not in top_similarities[:5]],
    size=min(5, len(tickets) - 5),
    replace=False
))
# Compute similarity matrix for selected tickets
# This creates a 10x10 matrix of pairwise similarities
selected_embeddings = embeddings[selected_indices]
similarity_matrix = cosine_similarity(selected_embeddings)

# Create the visualization
# LEFT PLOT: Similarity heatmap
# Shows pairwise similarity between all selected tickets
# Green = high similarity, Red = low similarity
fig, ax = plt.subplots(figsize=(9, 7))
im = ax.imshow(similarity_matrix, cmap="RdYlGn", vmin=similarity_matrix.min(), vmax=1.0)

labels = [tickets[i]['ticket_id'] for i in selected_indices]
ax.set_xticks(range(len(labels)))
ax.set_yticks(range(len(labels)))
ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

# Print the score inside each cell
for row in range(len(labels)):
    for col in range(len(labels)):
        ax.text(col, row, f"{similarity_matrix[row, col]:.2f}",
                ha="center", va="center", fontsize=8, color="black")

ax.set_title("Ticket Similarity Heatmap\n(first 5 = top matches to query, last 5 = random)")
fig.colorbar(im, ax=ax, label="Cosine similarity")
plt.tight_layout()
plt.show()

# ============================================================================
# PART 5: Experiment with Different Queries
# ============================================================================
#
# TEACHING POINT: Show that semantic search "understands" meaning
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#
# Notice how queries match tickets even without shared keywords:
#
# Query: "Database is timing out"
# Match: "Connection pool exhausted" (same concept, different words!)
#
# Query: "App crashes on iPhone"
# Match: "iOS application terminates unexpectedly" (synonyms work!)
#
# This is the MAGIC of embeddings!
#
# ============================================================================
print("\n" + "=" * 80)
print("PART 5: Try Different Queries")
print("=" * 80)

test_queries = [
    "Database is timing out",
    "Payment not working for foreign customers",
    "App crashes on iPhone",
    "Emails are not being sent"
]

print("\nTesting semantic search with different queries:")
for test_query in test_queries:
    # Generate query embedding
    query_resp = client.embeddings.create(input=[test_query], model=embedding_model)
    query_emb = np.array([query_resp.data[0].embedding])

    # Compare to all tickets
    sims = cosine_similarity(query_emb, embeddings)[0]
    top_idx = np.argmax(sims)

    print(f"\nQuery: '{test_query}'")
    print(f"  → Best match: {tickets[top_idx]['ticket_id']} - {tickets[top_idx]['title']}")
    print(f"  → Similarity: {sims[top_idx]:.4f}")

# ============================================================================
# SUMMARY
# ============================================================================
print("\n" + "=" * 80)
print("DEMO COMPLETE!")
print("=" * 80)