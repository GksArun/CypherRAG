import os
from dotenv import load_dotenv
from neo4j import GraphDatabase
from neo4j.debug import watch

load_dotenv()
watch("neo4j")  # prints detailed connection logs

with GraphDatabase.driver(
    os.getenv("NEO4J_URI"),
    auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
) as driver:
    driver.verify_connectivity()
    print("Connected")