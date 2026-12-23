import json
import os
import re
import shutil
import time
from operator import itemgetter  # Used in exercises/solutions for LCEL key extraction

from dotenv import load_dotenv
from pydantic import BaseModel, Field
# LangChain is a framework for building LLM applications
# Reference: https://python.langchain.com/docs/get_started/introduction
from langchain_openai import OpenAIEmbeddings, ChatOpenAI  # OpenAI integrations
from langchain_chroma import Chroma  # Vector database for similarity search
from langchain_text_splitters import RecursiveCharacterTextSplitter  # Smart text chunking
from langchain_core.documents import Document  # Document abstraction
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder  # Prompt templates
from langchain_core.messages import HumanMessage, AIMessage  # Chat history message types
from langchain_core.output_parsers import StrOutputParser  # Parse LLM output
from langchain_core.runnables import RunnablePassthrough  # Pass data through pipeline> lambda x:x
from sympy.physics.units import temperature

load_dotenv()

with open("../../data/synthetic_tickets.json", "r") as f:
    tickets = json.load(f)
print("Total Tickets : ", len(tickets))

documents=[]
for ticket in tickets:
    content = f"""
    Ticket ID: {ticket['ticket_id']}
    Title: {ticket['title']}
    Category: {ticket['category']}
    Priority: {ticket['priority']}
    Date: {ticket['created_date']} to {ticket['resolved_date']}

    Problem Description:
    {ticket['description']}

    Resolution:
    {ticket['resolution']}
        """.strip()
    doc = Document(
        page_content=content,  # The actual text content
        metadata={  # Structured data about the document
            'ticket_id': ticket['ticket_id'],
            'title': ticket['title'],
            'category': ticket['category'],
            'priority': ticket['priority'],
            'source': f"Ticket {ticket['ticket_id']}"
        }
    )
    documents.append(doc)

embeddings = OpenAIEmbeddings(
    model = os.getenv('OPENAI_EMBEDDING_MODEL', 'text-embedding-3-small')
)
persist_directory = "./rag_vectorstore"
if os.path.exists(persist_directory):
    try:
        shutil.rmtree(persist_directory)
    except PermissionError:
        persist_directory = f"./rag_vectorstore_{int(time.time())}"
        print(f"⚠ Vector store directory is locked; using {persist_directory} instead")

vector_store = Chroma.from_documents(
    persist_directory = persist_directory,
    embedding = embeddings,
    documents = documents,
    collection_name = "supportdesk_rag",
    collection_metadata = {"hnsw:space": "cosine"}  # Use cosine distance for similarity search
)
print("✓ Vector store created and persisted")
print("\n" + "="*80)
print("PART 2: Setting Up Retriever")
print("="*80)
retriever = vector_store.as_retriever(
    search_type='similarity',
    search_kwargs={"k": 3}
)
print("✓ Retriever configured:")
print(f"  - Search type: similarity")
print(f"  - Top-K results: 3")
print("\nTIP: k=3-5 is usually optimal. Too few → missing context, too many → noise")
test_query = "Users can't log in after changing passwords"
print(f"\nTest query: '{test_query}'")
retrieved_docs = retriever.invoke(test_query)

print(f"\nRetrieved {len(retrieved_docs)} documents:")
for i, doc in enumerate(retrieved_docs, 1):
    print(f"\n#{i} - {doc.metadata['ticket_id']}: {doc.metadata['title']}")
    print(f"  Category: {doc.metadata['category']}")

print("\n" + "="*80)
print("PART 3: Prompt Engineering for RAG")
print("="*80)
prompt_template = """You are SupportDesk AI, a technical support assistant that helps engineers troubleshoot issues using historical support ticket data.

CRITICAL RULES:
1. Answer using ONLY information from the provided context.
2. If the question is broad or underspecified, provide the best matching known issue(s) from context and state any assumptions.
3. If context is partially relevant, still provide the most likely troubleshooting guidance from relevant tickets.
4. If the answer is truly not present in context, say "I don't have enough information in the ticket history to answer that question."
5. DO NOT make up information or use external knowledge.
6. Always cite ticket IDs for every issue/resolution you mention.
7. If multiple tickets are relevant, summarize each briefly.

Context from support tickets:
{context}

Question: {question}

Helpful Answer (with ticket citations):"""

PROMPT = ChatPromptTemplate.from_template(prompt_template)
print("✓ Prompt template created with anti-hallucination rules:")
print("\n" + "-"*80)
print(prompt_template)
print("-"*80)

# ============================================================================
# PART 4: Initialize LLM
# ============================================================================
print("\n" + "="*80)
print("PART 4: Initializing Language Model")
print("="*80)

if os.getenv("OPENAI_API_KEY"):
    print("OpenAI API key found")
    llm = ChatOpenAI(
        model=os.getenv('OPENAI_CHAT_MODEL','gpt-4o-mini'),
        temperature=0,
        timeout=120,
        max_retries=3
    )
    print(f"✓ Using {os.getenv('OPENAI_CHAT_MODEL', 'gpt-4o-mini')}")
else:
    print("⚠ OpenAI API key not found!")
    print("  Please set OPENAI_API_KEY environment variable")
    print("  Or use Ollama: ollama pull llama2")
    print("\nFor this demo, we'll show the prompt without generating answers.")
    llm = None

# ============================================================================
# PART 5: Build RAG Chain using LCEL (LangChain Expression Language)
# ============================================================================
print("\n" + "="*80)
print("PART 5: Assembling RAG Chain")
print("="*80)

# Helper function to format retrieved documents
# This concatenates all retrieved document contents into a single context string
def format_docs(docs):
    """
    Convert a list of LangChain Document objects into a single context string.

    Why this helper exists:
    - Retrievers return `List[Document]` objects.
    - Prompt templates expect plain strings for `{context}`.
    - Joining with separators keeps boundaries visible to the LLM.
    """
    # Keep document boundaries explicit so the model can attribute facts by chunk.
    return "\n\n---\n\n".join([doc.page_content for doc in docs])
if llm:
    qa_chain = (
        {"context":retriever | format_docs , "question":RunnablePassthrough()} | PROMPT | llm | StrOutputParser()
    )
    print("✓ RAG chain assembled:")
    print("  Retriever → Context Injection → LLM → Answer")
    print("\nThis is the complete RAG pipeline! Query in → Answer out")
else:
    qa_chain = None
    print("⚠ LLM not available, showing architecture only")

# ============================================================================
# PART 5b: Answer Validation
# ============================================================================
print("\n" + "="*80)
print("PART 5b: Answer Validation")
print("="*80)

REFUSAL_PHRASE = "i don't have enough information"
TICKET_ID_PATTERN = re.compile(r"TICK-\d+", re.IGNORECASE)


class GroundednessVerdict(BaseModel):
    """Structured output of the LLM-as-judge groundedness check."""
    grounded: bool = Field(description="True only if every claim in the answer is supported by the context")
    score: float = Field(description="Fraction of claims supported by the context, from 0.0 to 1.0")
    unsupported_claims: list[str] = Field(default_factory=list, description="Claims NOT supported by the context")


JUDGE_PROMPT = ChatPromptTemplate.from_template(
    """You are a strict fact-checker for a RAG system.
Check whether every factual claim in the ANSWER is supported by the CONTEXT.
Use ONLY the context; ignore your own knowledge. Citations alone do not make a claim supported.

CONTEXT:
{context}

ANSWER:
{answer}"""
)


def validate_answer(answer, docs, judge_llm=None):
    """
    Validate a generated RAG answer against the documents it was generated from.

    Layer 1 (deterministic, free):
      - refusal detection
      - citation presence
      - citation validity (every cited ticket must be in the retrieved docs)
    Layer 2 (LLM-as-judge, one extra call): groundedness of the claims.

    Returns a dict with: status (PASS / WARN / FAIL / REFUSED), issues, cited, groundedness.
    """
    issues = []
    retrieved_ids = {d.metadata["ticket_id"].upper() for d in docs}
    cited = {c.upper() for c in TICKET_ID_PATTERN.findall(answer)}

    # A refusal is valid behaviour (e.g. off-topic question), so skip the other checks.
    if REFUSAL_PHRASE in answer.lower():
        return {"status": "REFUSED", "issues": [], "cited": sorted(cited), "groundedness": None}

    # Layer 1: citations
    if not cited:
        issues.append("No ticket citations in answer")
    invalid = cited - retrieved_ids
    if invalid:
        issues.append(f"Cites tickets not in retrieved context (possible hallucination): {sorted(invalid)}")

    # Layer 2: groundedness
    groundedness = None
    if judge_llm is not None:
        judge = JUDGE_PROMPT | judge_llm.with_structured_output(GroundednessVerdict)
        verdict = judge.invoke({"context": format_docs(docs), "answer": answer})
        groundedness = verdict.score
        if not verdict.grounded or verdict.unsupported_claims:
            issues.extend(f"Unsupported claim: {c}" for c in verdict.unsupported_claims)
            if not verdict.unsupported_claims:
                issues.append("Judge marked answer as not grounded")

    # Invalid citations or a low groundedness score are failures; anything else is a warning.
    if invalid or (groundedness is not None and groundedness < 0.7):
        status = "FAIL"
    elif issues:
        status = "WARN"
    else:
        status = "PASS"
    return {"status": status, "issues": issues, "cited": sorted(cited), "groundedness": groundedness}


def answer_with_validation(query):
    """Retrieve once, generate from exactly those docs, then validate against them."""
    docs = retriever.invoke(query)
    answer = (PROMPT | llm | StrOutputParser()).invoke(
        {"context": format_docs(docs), "question": query}
    )
    return answer, docs, validate_answer(answer, docs, judge_llm=llm)


print("✓ Validation layers: refusal detection, citation check, LLM groundedness judge")

print("\n" + "="*80)
print("PART 6: Testing the RAG System")
print("="*80)

test_queries = [
    "How do I fix authentication failures after password reset?",
    "What causes database connection timeouts?",
    "Why are emails not being delivered?",
    "How do I make the perfect pizza?"  # Should refuse to answer!
]

for query in test_queries:
    # Show retrieved context
    print(f"Query : {query}")
    docs = retriever.invoke(query)
    print(f"\nRetrieved {len(docs)} relevant tickets:")
    for i, doc in enumerate(docs, 1):
        print(f"\n  [{i}] {doc.metadata['ticket_id']}: {doc.metadata['title']}")
    if qa_chain:
        # Generate answer from the same docs we show below, then validate it
        print("\nGenerating answer...")
        result, docs, validation_result = answer_with_validation(query)

        print("\n" + "-" * 80)
        print("ANSWER:")
        print("-" * 80)
        print(result)

        print("\n" + "-" * 80)
        print("VALIDATION:")
        print("-" * 80)
        print(f"Status: {validation_result['status']}")
        print(f"Cited tickets: {validation_result['cited'] or 'none'}")
        if validation_result["groundedness"] is not None:
            print(f"Groundedness: {validation_result['groundedness']:.2f}")
        for issue in validation_result["issues"]:
            print(f"  ⚠ {issue}")

        print("\n" + "-" * 80)
        print("SOURCE DOCUMENTS:")
        print("-" * 80)
        for i, doc in enumerate(docs, 1):
            print(f"{i}. {doc.metadata['source']}")
    else:
        print("\n(LLM not configured - would generate answer here)")

print("\n" + "="*80)
print("PART 8: Conversation with History (Multi-Turn RAG)")
print("="*80)
if llm:
    condense_prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "Given the chat history and a follow-up question, rephrase the "
            "follow-up as a standalone question that includes all necessary "
            "context from the history. If the question is already standalone, "
            "return it unchanged.\n\n"
            "IMPORTANT: Output ONLY the rephrased question. Do NOT answer it. "
            "Do NOT include any explanation or additional text."
        ),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])
    # Chain that rewrites the question: dict → standalone question string
    condense_chain = condense_prompt | llm | StrOutputParser()

    # ── Step 2: Conversation-aware prompt ──────────────────────────────
    # MessagesPlaceholder expands the history list into the prompt at call time
    conv_prompt = ChatPromptTemplate.from_messages([
        ("system", """You are SupportDesk AI. Answer using the ticket context below and the chat history.
    Use chat history to resolve references like "that issue" or "that ticket".
    For factual claims, prioritize the retrieved context.
    If information is not available in context or history, say "I don't have that information."
    Always cite ticket IDs when available.

Context:
{context}"""),
        MessagesPlaceholder(variable_name="chat_history"),
        ("human", "{question}"),
    ])


    def ask_with_history(question, history):
        """Ask a question with query reformulation and history tracking.

        On the first turn (empty history), skip the condense step and send
        the question directly to the retriever. On follow-up turns, rewrite
        the question into a standalone query so the retriever finds the
        right documents (e.g. "that ticket" → "TICK-001").
        """
        if not history:
            # First turn: no history to condense, retrieve directly
            standalone = question
        else:
            # Follow-up turn: rewrite using history context
            # e.g. "What was the resolution for that ticket?" →
            #      "What was the resolution for ticket TICK-001?"
            standalone = condense_chain.invoke({
                "question": question, "chat_history": history
            })

        # Show what the retriever actually sees (useful for debugging)
        if standalone != question:
            print(f"         [Rewritten query → {standalone}]")

        # Retrieve docs using the standalone query and generate the answer
        context = format_docs(retriever.invoke(standalone))
        answer = (conv_prompt | llm | StrOutputParser()).invoke({
            "context": context,
            "chat_history": history,
            "question": question,  # Original question, not the rewritten one
        })

        history.append(HumanMessage(content=question))
        history.append(AIMessage(content=answer))
        return answer


    # ── Demonstrate a 3-turn conversation ──────────────────────────────────
    print("-" * 80)
    print("Multi-turn conversation demo:\n")
    history = []

    q1 = "How do I fix authentication failures after a password reset?"
    print(f"Turn 1 — User: {q1}")
    a1 = ask_with_history(q1, history)
    print(f"         Assistant: {a1[:300]}{'...' if len(a1) > 300 else ''}")
    print(f"         [chat_history now has {len(history)} messages]")

    q2 = "What was the ticket ID for that issue?"
    print(f"\nTurn 2 — User: {q2}")
    a2 = ask_with_history(q2, history)
    print(f"         Assistant: {a2[:300]}{'...' if len(a2) > 300 else ''}")
    print(f"         [chat_history now has {len(history)} messages]")

    q3 = "What was the resolution for that ticket?"
    print(f"\nTurn 3 — User: {q3}")
    a3 = ask_with_history(q3, history)
    print(f"         Assistant: {a3[:300]}{'...' if len(a3) > 300 else ''}")
    print(f"         [chat_history now has {len(history)} messages]")

    print(
        f"\n✓ History contains {len(history)} messages ({len(history) // 2} complete turns)"
    )
    print("TIP: In production, cap history to avoid token bloat:")
    print("       history = history[-6:]  # keep last 3 turns")

else:
    print("(LLM not configured — would run multi-turn conversation here)")
    print("\nKey pattern:\n")
    print("  history = []")
    print()
    print("  # Step 1: Rewrite follow-up into standalone query (skip if no history)")
    print("  if history:")
    print(
        "      standalone = condense_chain.invoke({'question': q, 'chat_history': history})"
    )
    print("  else:")
    print("      standalone = q")
    print()
    print(
        "  # Step 2: Retrieve using standalone query, generate with original question"
    )
    print("  context = format_docs(retriever.invoke(standalone))")
    print("  answer = (conv_prompt | llm | StrOutputParser()).invoke({")
    print("      'context': context, 'chat_history': history, 'question': q")
    print("  })")
    print()
    print("  history.append(HumanMessage(content=q))")
    print("  history.append(AIMessage(content=answer))")
    print()
    print("Query reformulation ensures the retriever gets meaningful queries")
    print("instead of vague pronouns like 'it' or 'that ticket'.")

