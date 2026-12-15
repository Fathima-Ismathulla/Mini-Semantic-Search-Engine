
import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np

# Step 1: Load dataset
df = pd.read_csv("documents.csv")

print("Total Documents:", len(df))

# Step 2: Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Step 3: Generate embeddings
embeddings = model.encode(
    df["content"].tolist(),
    show_progress_bar=True
)

# Step 4: Check embedding dimensions
print("\nEmbedding Shape:", embeddings.shape)

# Step 5: Display first document embedding
print("\nFirst Document:")
print(df.iloc[0]["title"])

print("\nEmbedding Vector:")
print(embeddings[0])

# Step 6: Save embeddings
np.save("document_embeddings.npy", embeddings)

print("\nEmbeddings saved successfully!")
