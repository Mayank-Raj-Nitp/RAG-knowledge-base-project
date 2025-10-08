import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ---  KNOWLEDGE BASE (Simulated Support Tickets - Data Preparation) ---
knowledge_base = {
    "doc_01": "Our product feature tracking requires a daily status report summarized by the AI model to help product managers.",
    "doc_02": "How to reset a forgotten user password? Look for the 'Forgot Password' link on the login page.",
    "doc_03": "The project management tool needs AI features for progress estimation and team workload analysis.",
    "doc_04": "What are the common issues with API integration? Check rate limits and authentication tokens first.",
    "doc_05": "We need to analyze historical support tickets to auto-generate quick solutions for similar incoming queries."
}
documents = list(knowledge_base.values())
doc_ids = list(knowledge_base.keys())

# --- VECTORIZATION  ---
# TfidfVectorizer 
vectorizer = TfidfVectorizer(stop_words='english')
doc_vectors = vectorizer.fit_transform(documents)

# --- RAG/QUERY GENERATION ---

def retrieve_and_generate(user_query, doc_vectors, vectorizer, documents):
    """
    Simulates Retrieval-Augmented Generation: finds the most relevant document (R) 
    and uses it to generate a synthesized answer (G).
    """
    # Vectorizing the user query (Query Generation/NLP)
    query_vector = vectorizer.transform([user_query])
    
    # Calclate cosine similarity (Retrieval step - simulates vector search)
    similarity_scores = cosine_similarity(query_vector, doc_vectors).flatten()
    
    #index of the most similar document
    most_similar_index = np.argmax(similarity_scores)
    retrieved_doc = documents[most_similar_index]
    similarity_score = similarity_scores[most_similar_index]
    
    # --- Simulated Generative Answer (Synthesis Step) ---
    if similarity_score > 0.3: # Threshold for relevance
        # AI-driven answer synthesis based on the retrieved document
        synthesized_answer = f"Solution derived from '{doc_ids[most_similar_index]}': The suggested action is to check the relevant document."
    else:
        synthesized_answer = "No highly relevant support information was found."
        
    return synthesized_answer, retrieved_doc, similarity_score

# --- 4. EXECUTION  ---
queries = [
    "How can AI assist product managers with tracking project status?",
    "I need a solution for a similar support ticket I got earlier.",
    "I have an API integration issue, what should I troubleshoot?"
]

print("--- Starting AI-Driven Query Generation and Solution Retrieval ---")
for i, query in enumerate(queries):
    print(f"\nQUERY {i+1}: {query}")
    answer, doc, score = retrieve_and_generate(query, doc_vectors, vectorizer, documents)
    
    print(f"  > Relevant Document Score: {score:.4f}")
    print(f"  > AI-Generated Solution: {answer}")
