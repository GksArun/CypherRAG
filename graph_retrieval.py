
"""
Module: graph_retrieval.py

Description:
    Retrieve relevant information from the Neo4j
    Knowledge Graph using Cypher queries.

    This module serves as the retrieval component
    of the TN Scheme AI Knowledge Graph RAG chatbot.

    The retrieval process uses graph-based queries
    without embeddings or vector similarity search.
"""


# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import os

from dotenv import load_dotenv
from neo4j import GraphDatabase


# ==========================================================
# 2. Configuration
# ==========================================================

# Load environment variables
load_dotenv(override=True)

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
        "Required Neo4j credentials are missing"
    )

# ==========================================================
# 3. Initialize Neo4j Database Driver
# ==========================================================

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USERNAME, NEO4J_PASSWORD)
)


# ==========================================================
# 4. Execute Cypher Retrieval Query
# ==========================================================

def execute_query(query, parameters=None):
    """
    Execute a read-only Cypher query against Neo4j.

    Args:
        query (str): Cypher retrieval query.
        parameters (dict, optional): Query parameters.

    Returns:
        list: Retrieved database records as dictionaries.
    """

    # Establish a read session with Neo4j
    with driver.session(
        database=NEO4J_DATABASE,
        default_access_mode="READ"
    ) as session:

        # Execute the Cypher query
        result = session.run(
            query,
            parameters=parameters or {}
        )

        # Convert records into dictionaries
        records = [record.data() for record in result]

        return records


# ==========================================================
# 5. Retrieve All Government Schemes
# ==========================================================

def get_all_schemes():
    """
    Retrieve all government scheme names from
    the Neo4j Knowledge Graph.

    Returns:
        list: Government scheme records.
    """

    query = """
    MATCH (s:Scheme)
    RETURN s.id AS scheme_name
    ORDER BY scheme_name
    """

    return execute_query(query)


# ==========================================================
# 6. Retrieve Schemes by Beneficiary
# ==========================================================

def get_schemes_by_beneficiary(beneficiary):
    """
    Retrieve government schemes available for
    a specified beneficiary group.

    Args:
        beneficiary (str): Beneficiary name.

    Returns:
        list: Matching government scheme records.
    """

    query = """
    MATCH (s:Scheme)-[:AVAILABLE_TO]->(b:Beneficiary)
    WHERE toLower(b.id) CONTAINS toLower($beneficiary)
    RETURN DISTINCT s.id AS scheme_name,
           b.id AS beneficiary
    ORDER BY scheme_name
    """

    parameters = {
        "beneficiary": beneficiary
    }

    return execute_query(query, parameters)


# ==========================================================
# 7. Retrieve Complete Scheme Details
# ==========================================================

def get_scheme_details(scheme_name):
    """
    Retrieve all directly connected information
    for a specified government scheme.

    Args:
        scheme_name (str): Full or partial scheme name.

    Returns:
        list: Matching scheme details and relationships.
    """

    query = """
    MATCH (s:Scheme)
    WHERE toLower(s.id) CONTAINS toLower($scheme_name)

    OPTIONAL MATCH (s)-[r]->(n)

    RETURN s.id AS scheme_name,
           type(r) AS relationship,
           labels(n) AS entity_type,
           n.id AS details

    ORDER BY scheme_name, relationship
    """

    parameters = {
        "scheme_name": scheme_name
    }

    return execute_query(query, parameters)


# ==========================================================
# 8. Execute Knowledge Graph Retrieval
# ==========================================================

def main():
    """
    Execute the government scheme retrieval workflow
    and display relevant Knowledge Graph information.
    """

    # Retrieve all government schemes
    schemes = get_all_schemes()

    print("\nAvailable Government Schemes")
    print("-" * 50)

    for index, scheme in enumerate(schemes, start=1):
        print(f"{index}. {scheme['scheme_name']}")

    print("\nTotal Schemes:", len(schemes))

    # Retrieve schemes by beneficiary
    beneficiary = input(
        "\nEnter beneficiary name: "
    ).strip()

    if beneficiary:

        beneficiary_schemes = get_schemes_by_beneficiary(
            beneficiary
        )

        print("\nMatching Government Schemes")
        print("-" * 50)

        if beneficiary_schemes:

            for scheme in beneficiary_schemes:
                print("Scheme:", scheme["scheme_name"])
                print("Beneficiary:", scheme["beneficiary"])
                print("-" * 50)

        else:
            print("No matching schemes found")

    # Retrieve complete scheme details
    scheme_name = input(
        "\nEnter scheme name: "
    ).strip()

    if scheme_name:

        scheme_details = get_scheme_details(scheme_name)

        print("\nGovernment Scheme Details")
        print("-" * 50)

        if scheme_details:

            for detail in scheme_details:
                print("Scheme:", detail["scheme_name"])
                print("Relationship:", detail["relationship"])
                print("Entity Type:", detail["entity_type"])
                print("Details:", detail["details"])
                print("-" * 50)

        else:
            print("No matching scheme details found")


# ==========================================================
# 9. Application Entry Point
# ==========================================================

if __name__ == "__main__":

    try:

        # Execute the graph retrieval workflow
        main()

    finally:

        # Release Neo4j database resources
        driver.close()

        print("\nNeo4j database connection closed")