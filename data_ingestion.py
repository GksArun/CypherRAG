
"""
Project: TN Scheme AI - Knowledge Graph RAG Chatbot
Module: Data Ingestion

Description:
    Extracts government scheme names and URLs from the
    Tamil Nadu Government website, loads individual scheme
    details using LangChain WebBaseLoader, and stores the
    extracted documents in JSON format.

Output:
    data/schemes_data.json
"""

# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import os
import json
import time
import requests

from bs4 import BeautifulSoup
from urllib.parse import urljoin
from langchain_core.documents import Document

# ==========================================================
# 2. Configuration
# ==========================================================

# Source URL containing the list of government schemes
URL = "https://www.tn.gov.in/scheme_list.php?dep_id=Mg=="

# HTTP headers to identify the application
HEADERS = {
    "User-Agent": "WebGraphAI/1.0"
}

# Maximum number of schemes to extract
MAX_SCHEMES = 30

# Output file path for storing extracted scheme data
OUTPUT_FILE = "data/schemes_data.json"



# ==========================================================
# 3. Fetch the Scheme Listing Page
# ==========================================================

# Send an HTTP GET request to retrieve the website content
response = requests.get(
    URL,
    headers=HEADERS,
    timeout=30
)

# Raise an exception if the HTTP request fails
response.raise_for_status()

# Parse the HTML response using BeautifulSoup
soup = BeautifulSoup(response.text, "html.parser")


# ==========================================================
# 4. Extract Scheme Names and URLs
# ==========================================================

# Initialize a list to store scheme names and URLs
scheme_links = []

# Iterate through all hyperlinks available on the webpage
for link in soup.find_all("a", href=True):

    # Extract the hyperlink URL and its display text
    href = link["href"]
    title = link.get_text(strip=True)

    # Filter only valid scheme detail hyperlinks
    if "scheme_details.php" in href and title:

        # Store the scheme name and its absolute URL
        scheme_links.append({
            "scheme_name": title,
            "source_url": urljoin(response.url, href)
        })

# Restrict the extraction to the configured scheme limit
scheme_links = scheme_links[:MAX_SCHEMES]

print("Total Schemes Identified:", len(scheme_links))


# ==========================================================
# 5. Load Individual Scheme Details
# ==========================================================

# Initialize a list to store LangChain Document objects
all_documents = []

# Iterate through the selected government schemes
for index, scheme in enumerate(scheme_links, 1):

    try:
        # Display the current extraction progress
        print(f"Loading {index}/{len(scheme_links)}")
        print(scheme["scheme_name"])

        # Retrieve the individual scheme webpage
        scheme_response = requests.get(
            scheme["source_url"],
            headers=HEADERS,
            timeout=30
        )

        # Validate the HTTP response
        scheme_response.raise_for_status()

        # Parse the scheme webpage
        scheme_soup = BeautifulSoup(
            scheme_response.text,
            "html.parser"
        )

        # Remove non-content HTML elements
        for tag in scheme_soup(["script", "style", "noscript"]):
            tag.decompose()

        # Extract text from the webpage
        page_content = scheme_soup.get_text(
            separator="\n",
            strip=True
        )

        # Create a LangChain Document with source metadata
        document = Document(
            page_content=page_content,
            metadata={
                "scheme_name": scheme["scheme_name"],
                "source": scheme_response.url,
                "title": (
                    scheme_soup.title.get_text(strip=True)
                    if scheme_soup.title else ""
                )
            }
        )

        # Store the extracted document
        all_documents.append(document)

    except Exception as e:

        # Log extraction errors and continue with the next scheme
        print(f"Failed: {scheme['scheme_name']}")
        print(f"Error: {e}")

    # Introduce a delay between website requests
    time.sleep(1)

print("Total Documents Loaded:", len(all_documents))

# ==========================================================
# 6. Prepare Extracted Data for JSON Storage
# ==========================================================

# Create the data directory if it does not already exist
os.makedirs("data", exist_ok=True)

# Convert LangChain Documents into JSON-compatible dictionaries
scheme_data = [
    {
        "page_content": doc.page_content,
        "metadata": doc.metadata
    }
    for doc in all_documents
]


# ==========================================================
# 7. Save Extracted Scheme Data
# ==========================================================

# Write the extracted content and metadata to a JSON file
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
    json.dump(
        scheme_data,
        f,
        indent=4,
        ensure_ascii=False
    )

# Display the completion message
print("Data saved successfully")
print(f"Output File: {OUTPUT_FILE}")
