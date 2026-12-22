
"""
Project: TN Scheme AI - Knowledge Graph RAG Chatbot
Module: Data Preprocessing

Description:
    Loads the extracted government scheme data, performs
    basic text cleaning and normalization, removes empty
    documents, and preserves source metadata for subsequent
    Knowledge Graph construction.

Input:
    data/schemes_data.json

Output:
    data/cleaned_schemes.json
"""

# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import json
import re


# ==========================================================
# 2. Configuration
# ==========================================================

# Input file containing raw extracted scheme data
INPUT_FILE = "data/schemes_data.json"

# Output file for storing cleaned scheme data
OUTPUT_FILE = "data/cleaned_schemes.json"


# ==========================================================
# 3. Load Extracted Scheme Data
# ==========================================================

# Read the raw scheme data from the JSON file
with open(INPUT_FILE, "r", encoding="utf-8") as f:
    scheme_data = json.load(f)

# Display the total number of input scheme documents
print("Total Input Schemes:", len(scheme_data))


# ==========================================================
# 4. Define Text Cleaning Function
# ==========================================================

def clean_text(text):
    """
    Performs basic text cleaning and whitespace normalization.

    Args:
        text (str): Raw text extracted from the scheme webpage.

    Returns:
        str: Cleaned and normalized text.
    """

    # Replace consecutive spaces and tabs with a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Replace multiple blank lines with a single newline
    text = re.sub(r"\n\s*\n", "\n", text)

    # Remove leading and trailing whitespace
    text = text.strip()

    # Return the cleaned text
    return text


# ==========================================================
# 5. Clean and Preprocess Scheme Documents
# ==========================================================

# Initialize a list to store cleaned scheme documents
cleaned_data = []

# Iterate through each extracted scheme document
for scheme in scheme_data:

    # Apply the text cleaning function to the raw content
    cleaned_content = clean_text(scheme["page_content"])

    # Retain only documents containing non-empty content
    if cleaned_content:

        # Store cleaned content while preserving original metadata
        cleaned_data.append({
            "page_content": cleaned_content,
            "metadata": scheme["metadata"]
        })

# Display the total number of cleaned scheme documents
print("Total Cleaned Schemes:", len(cleaned_data))

# Display the number of empty documents removed
print("Total Removed Schemes:", len(scheme_data) - len(cleaned_data))


# ==========================================================
# 6. Save Cleaned Scheme Data
# ==========================================================

# Write the cleaned documents and metadata to a JSON file
with open(OUTPUT_FILE, "w", encoding="utf-8") as f:

    json.dump(
        cleaned_data,
        f,
        indent=4,
        ensure_ascii=False
    )

# Display the completion message
print("Cleaned data saved successfully")
print(f"Output File: {OUTPUT_FILE}")