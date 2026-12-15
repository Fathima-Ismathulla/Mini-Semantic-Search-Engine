
import pandas as pd
import numpy as np

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# Load documents
df = pd.read_csv("documents.csv")

# Load embeddings
document_embeddings = np.load("document_embeddings.npy")

# Load model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Category selection
print("\nAvailable Categories:")
print("1. All")
print("2. Python")
print("3. NumPy")
print("4. Pandas")
print("5. Machine Learning")
print("6. AI")

choice = input("\nSelect category (1-6): ")

categories = {
    "1": "All",
    "2": "Python",
    "3": "NumPy",
    "4": "Pandas",
    "5": "Machine Learning",
    "6": "AI"
}

selected_category = categories.get(choice, "All")

# Get query
query = input("\nEnter your search query: ")

# Generate query embedding
query_embedding = model.encode([query])

# Calculate similarity
similarity_scores = cosine_similarity(
    query_embedding,
    document_embeddings
)[0]

# Add scores
df["similarity"] = similarity_scores

# Apply category filter
if selected_category != "All":
    df = df[df["category"] == selected_category]

# Rank results
results = df.sort_values(
    by="similarity",
    ascending=False
)


# Select number of results
top_n = input("\nHow many results do you want? (3/5/10): ")

if top_n not in ["3", "5", "10"]:
    top_n = "5"

top_n = int(top_n)

# Display selected number of results
print(f"\n===== TOP {top_n} SEARCH RESULTS =====")

for index, row in results.head(top_n).iterrows():
    print("\nTitle:", row["title"])
    print("Category:", row["category"])
    print("Similarity Score:", round(row["similarity"], 4))
    print("Content:", row["content"])

print("\nSearch completed successfully!")
