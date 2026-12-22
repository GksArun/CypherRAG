# CypherRAG

**LLM-powered Knowledge Graph Retrieval-Augmented Generation for Tamil Nadu government schemes**

CypherRAG transforms unstructured government website content into structured entities and relationships stored in Neo4j Aura Cloud. It converts natural-language questions into Cypher queries and uses retrieved graph records to generate context-grounded answers through a Streamlit chatbot.

The project implements pure KG-RAG without embeddings, vector databases or vector similarity search.

## Features

- Website data ingestion and text preprocessing
- Entity and relationship extraction using LangChain LLMGraphTransformer
- Knowledge Graph storage using Neo4j and Cypher
- Dynamic natural language-to-Cypher generation
- Graph-based retrieval and LLM-powered answer generation
- Streamlit chat interface with optional retrieval details

## Architecture

### Knowledge Graph construction

```mermaid
flowchart TD
    A[Government website] --> B[Data ingestion]
    B --> C[Text preprocessing]
    C --> D[Text splitting]
    D --> E[LLMGraphTransformer]
    E --> F[Graph documents JSON]
    F --> G[Neo4j Aura Cloud]
```

### Chatbot retrieval and generation

```mermaid
flowchart TD
    A[Streamlit user question] --> B[LLM: Cypher generation]
    B --> C[Query validation]
    C --> D[Neo4j graph retrieval]
    D --> E{Matching records?}
    E -->|Yes| F[LLM: Answer generation]
    E -->|No| H[No matching information]
    F --> G[Streamlit response]
    H --> G
```

## Technology stack

| Technology | Purpose |
|---|---|
| Python | Application development |
| Requests and BeautifulSoup | Website scraping |
| LangChain | Prompt templates and LLM orchestration |
| LLMGraphTransformer | Entity and relationship extraction |
| OpenAI | Cypher and answer generation |
| Neo4j Aura Cloud | Knowledge Graph database |
| Cypher | Graph query language |
| Streamlit | Chatbot interface |

## Knowledge Graph schema

```mermaid
flowchart LR
    S[Scheme] -->|BELONGS_TO| D[Department]
    S -->|AVAILABLE_TO| B[Beneficiary]
    S -->|HAS_ELIGIBILITY| E[Eligibility]
    S -->|PROVIDES| F[Benefit]
    S -->|REQUIRES| R[Document]
    S -->|HAS_APPLICATION_MODE| A[ApplicationMode]
```

Each node uses an `id` property. Unique constraints and `MERGE` operations help prevent exact duplicate nodes and relationships.

## Project structure

```text
WebGraph AI/
├── data/
│   ├── schemes_data.json
│   ├── cleaned_schemes.json
│   └── graph_documents.json
├── data_ingestion.py
├── data_preprocessing.py
├── entity_extraction.py
├── graph_storage.py
├── graph_retrieval.py
├── cypher_generation.py
├── answer_generation.py
├── app.py
├── .env
├── .gitignore
├── requirements.txt
└── README.md
```

| Module | Responsibility |
|---|---|
| `data_ingestion.py` | Extract website content and metadata |
| `data_preprocessing.py` | Clean extracted text |
| `entity_extraction.py` | Split documents and extract graph entities and relationships |
| `graph_storage.py` | Store graph documents in Neo4j |
| `graph_retrieval.py` | Validate and execute Cypher retrieval queries |
| `cypher_generation.py` | Convert user questions into Cypher |
| `answer_generation.py` | Generate answers from retrieved graph records |
| `app.py` | Integrate the KG-RAG workflow into Streamlit |

## Installation

### Prerequisites

- Python and pip (Python 3.11 or 3.12 recommended)
- OpenAI API key
- Neo4j Aura instance and credentials
- Internet connection

### 1. Create a virtual environment

From the project directory, on macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
python -m pip check
```

The project uses `requests`, `beautifulsoup4`, `python-dotenv`, `langchain-core`, `langchain-text-splitters`, `langchain-openai`, `langchain-experimental`, `neo4j` and `streamlit`. Preserve compatible versions in your working environment.

### 3. Configure environment variables

Create a `.env` file in the project root:

```dotenv
OPENAI_API_KEY=your_openai_api_key
OPENAI_MODEL=gpt-4.1-mini
NEO4J_URI=neo4j+s://your-instance.databases.neo4j.io
NEO4J_USERNAME=your_neo4j_username
NEO4J_PASSWORD=your_neo4j_password
NEO4J_DATABASE=neo4j
```

Use the database name and connection details supplied by Aura. Never commit credentials. Add `.env`, `.venv/` and `__pycache__/` to `.gitignore`.

## Build the Knowledge Graph

The project uses the [Tamil Nadu government scheme website](https://www.tn.gov.in/scheme_list.php?dep_id=Mg==) as its source, with ingestion configured to target up to 30 schemes. Actual coverage depends on website accessibility and extraction quality.

Run these scripts in order when building the graph for the first time:

```bash
python data_ingestion.py
python data_preprocessing.py
python entity_extraction.py
python graph_storage.py
```

Entity extraction consumes LLM tokens. Graph storage uses Neo4j directly and does not require an LLM call. If graph documents have already been generated, reuse them rather than repeating extraction. If the graph is already stored in Aura, skip this entire build stage.

## Launch the chatbot

Before enabling dynamic Cypher execution, configure read-only database credentials for retrieval. Graph construction requires separate write-capable credentials. If your Aura configuration cannot enforce read-only permissions, use predefined parameterized queries instead of executing arbitrary LLM-generated Cypher.

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501).

No FastAPI server or Docker deployment is required.

## Example questions

- How many schemes are available?
- List all departments.
- Which schemes are available for students?
- What documents are required for a particular scheme?
- What benefits does a particular scheme provide?

### Example Cypher query

For the question **How many schemes are available?**, the LLM may generate:

```cypher
MATCH (s:Scheme)
RETURN count(s) AS total_schemes
```

Neo4j returns the matching record, which is supplied to the answer-generation LLM along with the original question. This example is illustrative; generated queries and results depend on the actual graph.

## LLM token usage

| Operation | LLM calls |
|---|---:|
| Dynamic Cypher generation | 1 |
| Neo4j graph retrieval | 0 |
| Answer generation | 1 |
| Normal successful question | 2 |
| Question with no matching records | 1 |

Actual token consumption depends on prompt size, retrieved context and answer length. Initial graph extraction incurs separate LLM usage. API retries may result in additional requests.

## Traditional RAG vs CypherRAG

| Traditional vector RAG | CypherRAG |
|---|---|
| Embedding-based query representation | Natural language-to-Cypher |
| Vector database | Neo4j Knowledge Graph |
| Vector similarity search | Graph pattern matching and traversal |
| Retrieved text chunks | Retrieved graph records |
| LLM-generated answer | LLM-generated graph-grounded answer |

## Current limitations and future enhancements

- Add official source URLs and provenance to graph records for verifiable citations.
- Improve entity normalization, deduplication and extraction accuracy.
- Add conversational context for follow-up questions; current chat history is primarily for display.
- Strengthen query validation and enforce least-privilege database access. Keyword filtering and driver read mode alone are not security guarantees.
- Evaluate generated Cypher, retrieval completeness and answer faithfulness against actual scheme data.
- Track token usage and optimize prompt and context sizes.

This is an educational prototype, not an official government service. Scheme information may be incomplete or outdated; verify eligibility and benefits with official government sources. The end-to-end application should be verified against the configured Aura database before use.
