
"""
Project: TN Scheme AI - Knowledge Graph RAG Chatbot
Module: Entity and Relationship Extraction

Description:
    Loads preprocessed government scheme data, converts
    JSON records into LangChain Document objects, and
    splits documents into manageable text chunks for
    subsequent Knowledge Graph extraction.

Input:
    data/cleaned_schemes.json
"""


# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import json
import os

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_experimental.graph_transformers import LLMGraphTransformer

# ==========================================================
# 2. Configuration
# ==========================================================

# Load environment variables from the .env file
load_dotenv()

# Input file containing preprocessed scheme data
INPUT_FILE = "data/cleaned_schemes.json"

# Output file for storing extracted graph documents
OUTPUT_FILE = "data/graph_documents.json"

# Text splitting configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200

# OpenAI model configuration
MODEL_NAME = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

# Validate the OpenAI API key
if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("OPENAI_API_KEY is not configured")

# Allowed entity types for government scheme extraction
ALLOWED_NODES = [
    "Scheme",
    "Department",
    "Beneficiary",
    "Eligibility",
    "Benefit",
    "Document",
    "ApplicationMode"
]

# Allowed relationships between specific entity types
# Format: (Source Node, Relationship, Target Node)

ALLOWED_RELATIONSHIPS = [
    ("Scheme", "BELONGS_TO", "Department"),
    ("Scheme", "AVAILABLE_TO", "Beneficiary"),
    ("Scheme", "HAS_ELIGIBILITY", "Eligibility"),
    ("Scheme", "PROVIDES", "Benefit"),
    ("Scheme", "REQUIRES", "Document"),
    ("Scheme", "HAS_APPLICATION_MODE", "ApplicationMode")
]

# ==========================================================
# 3. Load Preprocessed Scheme Data
# ==========================================================

# Read cleaned scheme data from the JSON file
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    scheme_data = json.load(f)

print("Total Schemes Loaded:", len(scheme_data))


# ==========================================================
# 4. Convert JSON Data into LangChain Documents
# ==========================================================

# Reconstruct LangChain Documents while preserving metadata
documents = [
    Document(
        page_content=scheme["page_content"],
        metadata=scheme["metadata"]
    )
    for scheme in scheme_data
]

print("Total Documents Created:", len(documents))


# ==========================================================
# 5. Initialize Text Splitter
# ==========================================================

# Configure the recursive character text splitter
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    length_function=len,
    add_start_index=True
)


# ==========================================================
# 6. Split Documents into Chunks
# ==========================================================

# Split documents while preserving source metadata
chunks = text_splitter.split_documents(documents)

# Include the scheme name in every chunk to preserve
# context during entity and relationship extraction
for chunk in chunks:

    scheme_name = chunk.metadata.get("scheme_name", "")

    if scheme_name:
        chunk.page_content = (
            f"Scheme Name: {scheme_name}\n"
            f"{chunk.page_content}"
        )


# ==========================================================
# 7. Inspect the First Chunk
# ==========================================================

# Verify the extracted content and associated metadata
if chunks:

    print("\nFirst Chunk Content:")
    print(chunks[0].page_content)

    print("\nFirst Chunk Metadata:")
    print(chunks[0].metadata)

    print("\nFirst Chunk Length:")
    print(len(chunks[0].page_content))


# ==========================================================
# 8. Initialize Large Language Model
# ==========================================================

# Initialize the OpenAI chat model for entity
# and relationship extraction
llm = ChatOpenAI(
    model=MODEL_NAME,
    temperature=0,
    timeout=60,
    max_retries=2
)

print("LLM initialized successfully")
print("Model Name:", MODEL_NAME)


# ==========================================================
# 9. Initialize LLM Graph Transformer
# ==========================================================

# Configure the graph transformer to extract only
# domain-specific entities and relationships
graph_transformer = LLMGraphTransformer(
    llm=llm,
    allowed_nodes=ALLOWED_NODES,
    allowed_relationships=ALLOWED_RELATIONSHIPS,
    strict_mode=True,
    additional_instructions=(
        "Extract only information explicitly stated in "
        "the government scheme content. "
        "Use the provided scheme name as the central entity. "
        "Preserve eligibility conditions, monetary amounts "
        "and required documents accurately. "
        "Do not invent missing information. "
        "Ignore website navigation and unrelated content."
    )
)

print("Graph Transformer initialized successfully")

# ==========================================================
# 10. Convert Text Chunks into Graph Documents
# ==========================================================

# Validate the availability of text chunks
if not chunks:
    raise ValueError("No text chunks available for extraction")

# Convert all text chunks into structured graph documents
graph_documents = graph_transformer.convert_to_graph_documents(
    chunks
)

print("Total Graph Documents:", len(graph_documents))


# ==========================================================
# 13. Save Extracted Graph Documents
# ==========================================================

# Convert GraphDocument objects into JSON-compatible
# dictionaries containing nodes, relationships and source
graph_data = [
    graph_document.model_dump(mode="json")
    for graph_document in graph_documents
]

# Create the output directory if it does not exist
os.makedirs("data", exist_ok=True)

# Write the extracted graph documents to a JSON file
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    json.dump(
        graph_data,
        f,
        indent=4,
        ensure_ascii=False
    )

# Display the completion message
print("\nGraph documents saved successfully")
print("Output File:", OUTPUT_FILE)


# ==========================================================
# 14. Display Graph Extraction Summary
# ==========================================================

# Calculate the total number of extracted nodes
total_nodes = sum(
    len(doc.nodes)
    for doc in graph_documents
)

# Calculate the total number of extracted relationships
total_relationships = sum(
    len(doc.relationships)
    for doc in graph_documents
)

# Display the overall graph extraction summary
print("\nGraph Extraction Summary")
print("-" * 50)

print("Total Scheme Documents:", len(documents))
print("Total Text Chunks:", len(chunks))
print("Total Graph Documents:", len(graph_documents))
print("Total Extracted Nodes:", total_nodes)
print("Total Extracted Relationships:", total_relationships)