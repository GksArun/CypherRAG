
"""
Knowledge Graph Storage Module

Loads extracted graph documents from a JSON file
and stores entities and relationships in Neo4j
using the official Neo4j Python driver.

This module does not perform LLM-based extraction
or consume LLM API tokens.
"""

# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import json
import os

from dotenv import load_dotenv
from neo4j import GraphDatabase

# ==========================================================
# 2. Configuration
# ==========================================================

# Load environment variables
load_dotenv()

# Input file containing extracted graph documents
INPUT_FILE = "data/graph_documents.json"

# Neo4j database configuration
NEO4J_URI = os.getenv("NEO4J_URI")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD")
NEO4J_DATABASE = os.getenv("NEO4J_DATABASE", "neo4j")

# Validate required environment variables
if not all([
    NEO4J_URI,
    NEO4J_USERNAME,
    NEO4J_PASSWORD
]):
    raise ValueError(
        "Neo4j configuration is missing in the .env file"
    )

# Allowed node labels for knowledge graph storage
ALLOWED_NODES = [
    "Scheme",
    "Department",
    "Beneficiary",
    "Eligibility",
    "Benefit",
    "Document",
    "ApplicationMode"
]

# Allowed relationship patterns for graph storage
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
# 3. Load Extracted Graph Documents
# ==========================================================

# Read previously extracted graph data
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    graph_data = json.load(f)

# Validate the availability of graph documents
if not graph_data:
    raise ValueError("No graph documents available")

print("Total Graph Documents:", len(graph_data))

# ==========================================================
# 4. Initialize Neo4j Database Driver
# ==========================================================

# Create the Neo4j database driver
driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(
        NEO4J_USERNAME,
        NEO4J_PASSWORD
    )
)


# ==========================================================
# 5. Create Node Uniqueness Constraints
# ==========================================================

def create_constraints(session):
    """
    Create uniqueness constraints for all allowed
    node labels using the entity ID property.
    """

    for node_type in ALLOWED_NODES:

        # Generate a unique constraint name
        constraint_name = f"{node_type.lower()}_id_unique"

        # Create the constraint if it does not exist
        query = f"""
        CREATE CONSTRAINT {constraint_name} IF NOT EXISTS
        FOR (n:{node_type})
        REQUIRE n.id IS UNIQUE
        """

        session.run(query).consume()

    print("Node uniqueness constraints created successfully")


# ==========================================================
# 6. Store Extracted Nodes
# ==========================================================

def store_nodes(session, graph_data):
    """
    Store extracted entities as Neo4j nodes.

    Existing nodes are reused through MERGE to
    prevent duplicate entities during repeated imports.
    """

    processed_nodes = 0

    # Iterate through all extracted graph documents
    for graph_document in graph_data:

        # Retrieve nodes from the current graph document
        nodes = graph_document.get("nodes", [])

        for node in nodes:

            node_id = node.get("id")
            node_type = node.get("type")

            # Skip nodes with missing or unsupported values
            if not node_id or node_type not in ALLOWED_NODES:
                continue

            # Create or reuse the node using its unique ID
            query = f"""
            MERGE (n:{node_type} {{id: $node_id}})
            """

            # Execute the parameterized Cypher query
            session.run(
                query,
                node_id=node_id
            ).consume()

            processed_nodes += 1

    print("Total Node Records Processed:", processed_nodes)


# ==========================================================
# 7. Store Extracted Relationships
# ==========================================================

def store_relationships(session, graph_data):
    """
    Store extracted relationships between existing
    Neo4j nodes using MATCH and MERGE operations.

    Validate relationship patterns against the
    predefined knowledge graph schema.
    """

    processed_relationships = 0

    # Iterate through all extracted graph documents
    for graph_document in graph_data:

        # Retrieve extracted relationships
        relationships = graph_document.get(
            "relationships", []
        )

        for relationship in relationships:

            # Retrieve source and target entities
            source = relationship.get("source", {})
            target = relationship.get("target", {})

            # Retrieve source node details
            source_id = source.get("id")
            source_type = source.get("type")

            # Retrieve target node details
            target_id = target.get("id")
            target_type = target.get("type")

            # Retrieve relationship type
            relationship_type = relationship.get("type")

            # Validate source and target IDs
            if not source_id or not target_id:
                continue

            # Construct the relationship pattern
            relationship_pattern = (
                source_type,
                relationship_type,
                target_type
            )

            # Skip unsupported relationship patterns
            if relationship_pattern not in ALLOWED_RELATIONSHIPS:
                continue

            # Match existing nodes and merge relationship
            query = f"""
            MATCH (s:{source_type} {{id: $source_id}})
            MATCH (t:{target_type} {{id: $target_id}})
            MERGE (s)-[r:{relationship_type}]->(t)
            RETURN count(r) AS matched
            """

            # Execute the parameterized Cypher query
            result = session.run(
                query,
                source_id=source_id,
                target_id=target_id
            ).single()

            # Count successfully matched relationships
            if result and result["matched"] > 0:
                processed_relationships += 1

    print(
        "Total Relationship Records Processed:",
        processed_relationships
    )

print("Neo4j URI:", NEO4J_URI)
print("Neo4j Database:", NEO4J_DATABASE)
    


# ==========================================================
# 8. Display Knowledge Graph Summary
# ==========================================================

def display_graph_summary(session):
    """
    Retrieve and display the actual number of
    nodes and relationships stored in Neo4j.
    """

    # Retrieve total node count
    node_result = session.run("""
        MATCH (n)
        RETURN count(n) AS total_nodes
    """).single()

    # Retrieve total relationship count
    relationship_result = session.run("""
        MATCH ()-[r]->()
        RETURN count(r) AS total_relationships
    """).single()

    # Display database summary
    print("\nKnowledge Graph Summary")
    print("-" * 50)

    print("Total Nodes:", node_result["total_nodes"])

    print(
        "Total Relationships:",
        relationship_result["total_relationships"]
    )

# ==========================================================
# 9. Execute Knowledge Graph Storage
# ==========================================================

try:

    # Establish a session with the Neo4j database
    with driver.session(database=NEO4J_DATABASE) as session:

        # Create node uniqueness constraints
        create_constraints(session)

        # Store extracted entities as nodes
        store_nodes(session, graph_data)

        # Store relationships between nodes
        store_relationships(session, graph_data)

        # Display the actual database summary
        display_graph_summary(session)

        # Display successful completion message
        print("\nKnowledge Graph stored successfully")

finally:

    # Release Neo4j database resources
    driver.close()

    print("Neo4j database connection closed")