import os
import math
import time
import pickle
import gzip
from heapq import nlargest
import string

# params 

# Absolute path of the project directory
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Path to the dataset directory
DATASET_DIR = os.path.join(BASE_DIR, "DATA", "20_newsgroups")

# File where the built index is stored
INDEX_FILE = os.path.join(BASE_DIR, "index_champion.pkl.gz")

# Number of results returned per query
TOP_K = 15

# Maximum number of documents stored per term (Champion List size)
CHAMPION_SIZE = 100

MAX_FILES = None

# stopword list
STOPWORDS = {
    "the","is","in","at","of","on","and","a","to","for",
    "with","that","this","it","as","an","be","are","was"
}

# Translation table for fast punctuation removal
PUNCT_TABLE = str.maketrans("", "", string.punctuation)

# text preprocessing

def extract_body(text):
    """
    Removes email/news headers.
    In the 20 Newsgroups dataset, headers end at the first blank line.
    """
    parts = text.split("\n\n", 1)
    return parts[1] if len(parts) == 2 else text


def tokenize(text):
    """
    Converts raw text into a list of tokens:
    - lowercase
    - punctuation removal
    - whitespace tokenization
    - stopword removal
    """
    clean_text = text.lower().translate(PUNCT_TABLE)
    tokens = []

    for word in clean_text.split():
        if word not in STOPWORDS and len(word) > 2:
            tokens.append(word)

    return tokens

## indexing 

def build_index():
    """
    Builds an optimized inverted index with:
    - TF-IDF weighting
    - Champion lists
    - Precomputed document norms
    Also prints time taken by each major phase.
    """

    postings = {}          
    doc_frequency = {}     
    doc_paths = []        

    overall_start = time.time()

    doc_id = 0
    file_count = 0

 # paarsing and tokenization 

    parse_start = time.time()

    for root, _, files in os.walk(DATASET_DIR):
        for filename in files:
            file_count += 1

            if MAX_FILES and file_count > MAX_FILES:
                break

            file_path = os.path.join(root, filename)

            try:
                with open(file_path, "r", errors="ignore") as f:
                    text = extract_body(f.read())
            except:
                continue

            tokens = tokenize(text)
            doc_paths.append(file_path)

            if not tokens:
                doc_id += 1
                continue

            tf = {}
            for token in tokens:
                tf[token] = tf.get(token, 0) + 1

            for word, count in tf.items():
                if word not in postings:
                    postings[word] = {}
                    doc_frequency[word] = 0

                postings[word][doc_id] = count
                doc_frequency[word] += 1

            doc_id += 1

        if MAX_FILES and file_count > MAX_FILES:
            break

    parse_end = time.time()
    parsing_time = parse_end - parse_start

    total_docs = doc_id

# tf-idf

    tfidf_start = time.time()

    tfidf_index = {}
    doc_norms = [0.0] * total_docs

    for word in postings:
        idf = math.log(total_docs / (1 + doc_frequency[word]))
        tfidf_list = []

        for doc_id, tf in postings[word].items():
            tfidf_value = tf * idf
            tfidf_list.append((doc_id, tfidf_value))
            doc_norms[doc_id] += tfidf_value * tfidf_value

        tfidf_index[word] = tfidf_list

    for i in range(total_docs):
        doc_norms[i] = math.sqrt(doc_norms[i])

    tfidf_end = time.time()
    tfidf_time = tfidf_end - tfidf_start

    # champion list

    champion_start = time.time()

    champion_index = {}
    for word, tfidf_list in tfidf_index.items():
        champion_index[word] = nlargest(
            CHAMPION_SIZE,
            tfidf_list,
            key=lambda x: x[1]
        )

    champion_end = time.time()
    champion_time = champion_end - champion_start

    overall_end = time.time()
    total_time = overall_end - overall_start

    print("\nIndex Build Timing Report")
    print("-------------------------")
    print(f"Parsing & tokenization : {parsing_time:.2f} seconds")
    print(f"TF-IDF computation     : {tfidf_time:.2f} seconds")
    print(f"Champion list creation : {champion_time:.2f} seconds")
    print(f"Total indexing time    : {total_time:.2f} seconds")
    print(f"Documents indexed      : {total_docs}")
    print(f"Vocabulary size        : {len(champion_index)}")

    return champion_index, doc_paths, doc_norms, total_docs

# searching 

def search(query, index, doc_paths, doc_norms, total_docs):
    """
    Executes a query using cosine similarity over champion lists.
    """

    query_tokens = tokenize(query)
    if not query_tokens:
        return []

    query_tf = {}
    for token in query_tokens:
        query_tf[token] = query_tf.get(token, 0) + 1

    query_tfidf = {}
    query_norm = 0.0

    for word, tf in query_tf.items():
        if word not in index:
            continue

        idf = math.log(total_docs / (1 + len(index[word])))
        value = tf * idf
        query_tfidf[word] = value
        query_norm += value * value

    query_norm = math.sqrt(query_norm)
    if query_norm == 0:
        return []

    scores = {}

    for word, q_value in query_tfidf.items():
        for doc_id, doc_value in index[word]:
            scores[doc_id] = scores.get(doc_id, 0.0) + q_value * doc_value

    results = []
    for doc_id, dot_product in scores.items():
        denom = query_norm * doc_norms[doc_id]
        if denom > 0:
            results.append((dot_product / denom, doc_id))

    return nlargest(TOP_K, results, key=lambda x: x[0])

# main 

def main():
    # load index if it exists
    if os.path.exists(INDEX_FILE):
        load_start = time.time()
        with gzip.open(INDEX_FILE, "rb") as f:
            index, doc_paths, doc_norms, total_docs = pickle.load(f)
        load_end = time.time()

        print(f"Index loaded in {(load_end - load_start):.2f} seconds")
        print(f"Documents indexed: {total_docs}")
        print(f"Vocabulary size: {len(index)}")
    else:
        index, doc_paths, doc_norms, total_docs = build_index()
        with gzip.open(INDEX_FILE, "wb") as f:
            pickle.dump((index, doc_paths, doc_norms, total_docs), f)

    #  query loop 
    while True:
        query = input("\nEnter query (or 'exit'): ").strip()
        if query.lower() == "exit":
            break

        start = time.time()
        results = search(query, index, doc_paths, doc_norms, total_docs)
        end = time.time()

        if not results:
            print("No results found.")
            continue

        for rank, (score, doc_id) in enumerate(results, 1):
            print(f"{rank}. Score={score:.4f} | {doc_paths[doc_id]}")

        print(f"Query time: {(end - start) * 1000:.2f} ms")

if __name__ == "__main__":
    main()
