
import streamlit as st
import pandas as pd
import numpy as np
import sqlite3

from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# --------------------------------------------------
# 1. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Mini Semantic Search Engine",
    page_icon="🔍",
    layout="wide"
)

st.title("🔍 Mini Semantic Search Engine")

st.write(
    "Search documents using Artificial Intelligence "
    "and Semantic Similarity."
)

# --------------------------------------------------
# 2. SQLITE DATABASE CONFIGURATION
# --------------------------------------------------

DB_NAME = "search_history.db"


def initialize_database():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS search_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            search_query TEXT NOT NULL,
            category TEXT NOT NULL,
            search_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)

    conn.commit()
    conn.close()


def save_search(query, category):

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("""
        INSERT INTO search_history
        (search_query, category)
        VALUES (?, ?)
    """, (query, category))

    conn.commit()
    conn.close()


def get_search_history():

    conn = sqlite3.connect(DB_NAME)

    history = pd.read_sql_query("""
        SELECT
            id,
            search_query,
            category,
            search_time
        FROM search_history
        ORDER BY id DESC
    """, conn)

    conn.close()

    return history


def clear_search_history():

    conn = sqlite3.connect(DB_NAME)

    cursor = conn.cursor()

    cursor.execute("DELETE FROM search_history")

    conn.commit()
    conn.close()


# Initialize database
initialize_database()

# --------------------------------------------------
# 3. LOAD MODEL
# --------------------------------------------------

@st.cache_resource
def load_model():

    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()

# --------------------------------------------------
# 4. LOAD DOCUMENTS AND EMBEDDINGS
# --------------------------------------------------

@st.cache_data
def load_data():

    documents = pd.read_csv("documents.csv")

    embeddings = np.load("document_embeddings.npy")

    return documents, embeddings


df, document_embeddings = load_data()

# --------------------------------------------------
# 5. ADD NEW DOCUMENT
# --------------------------------------------------

st.markdown("---")

st.header("➕ Add New Document")

new_title = st.text_input("Document Title")

new_category = st.selectbox(
    "Document Category",
    [
        "Python",
        "NumPy",
        "Pandas",
        "Machine Learning",
        "AI"
    ],
    key="new_category"
)

new_content = st.text_area("Document Content")

if st.button("Add Document"):

    if new_title.strip() and new_content.strip():

        if new_title.strip().lower() in (
            df["title"].astype(str).str.lower().values
        ):

            st.warning("This document title already exists.")

        else:

            new_id = int(df["id"].max()) + 1

            new_document = pd.DataFrame([{
                "id": new_id,
                "title": new_title.strip(),
                "category": new_category,
                "content": new_content.strip()
            }])

            updated_df = pd.concat(
                [df, new_document],
                ignore_index=True
            )

            updated_embeddings = model.encode(
                updated_df["content"].tolist()
            )

            updated_df.to_csv(
                "documents.csv",
                index=False
            )

            np.save(
                "document_embeddings.npy",
                updated_embeddings
            )

            load_data.clear()

            st.success("New document added successfully!")

            st.rerun()

    else:

        st.warning(
            "Please enter both document title and content."
        )

# --------------------------------------------------
# 6. SEARCH SETTINGS
# --------------------------------------------------

st.markdown("---")

st.header("🔎 Search Documents")

st.sidebar.header("Search Settings")

category = st.sidebar.selectbox(
    "Select Category",
    [
        "All",
        "Python",
        "NumPy",
        "Pandas",
        "Machine Learning",
        "AI"
    ]
)

top_n = st.sidebar.selectbox(
    "Number of Results",
    [3, 5, 10]
)

# --------------------------------------------------
# 7. SEARCH QUERY
# --------------------------------------------------

query = st.text_input(
    "Enter your search query",
    placeholder="Example: What is NumPy used for?"
)

# --------------------------------------------------
# 8. SEMANTIC SEARCH + SQLITE SAVE
# --------------------------------------------------

if st.button("Search"):

    if query.strip():

        # Save search permanently in SQLite
        save_search(
            query.strip(),
            category
        )

        # Generate query embedding
        query_embedding = model.encode([query])

        # Calculate cosine similarity
        scores = cosine_similarity(
            query_embedding,
            document_embeddings
        )[0]

        results = df.copy()

        results["similarity"] = scores

        # Apply category filter
        if category != "All":

            results = results[
                results["category"] == category
            ]

        # Sort results
        results = results.sort_values(
            by="similarity",
            ascending=False
        )

        st.subheader("Search Results")

        st.write(
            f"Showing Top {min(top_n, len(results))} Results"
        )

        if len(results) == 0:

            st.warning(
                "No documents found in this category."
            )

        else:

            for _, row in results.head(top_n).iterrows():

                st.markdown("---")

                st.subheader(row["title"])

                st.write("Category:", row["category"])

                st.write(
                    "Similarity Score:",
                    round(row["similarity"], 4)
                )

                st.write(row["content"])

    else:

        st.warning("Please enter a search query.")

# --------------------------------------------------
# 9. LOAD PERMANENT SEARCH HISTORY
# --------------------------------------------------

history_df = get_search_history()

total_searches = len(history_df)

unique_searches = (
    history_df["search_query"].nunique()
    if total_searches > 0 else 0
)

# --------------------------------------------------
# 10. ANALYTICS DASHBOARD
# --------------------------------------------------

st.markdown("---")

st.header("📊 Document Analytics Dashboard")

total_documents = len(df)

total_categories = df["category"].nunique()

document_category_counts = df["category"].value_counts()

# Search query analytics
if total_searches > 0:

    query_counts = (
        history_df["search_query"]
        .value_counts()
    )

    most_searched_query = query_counts.index[0]

    most_search_count = int(query_counts.iloc[0])

    category_search_counts = (
        history_df["category"]
        .value_counts()
    )

    most_searched_category = (
        category_search_counts.index[0]
    )

else:

    query_counts = pd.Series(dtype="int64")

    category_search_counts = pd.Series(dtype="int64")

    most_searched_query = "No searches yet"

    most_search_count = 0

    most_searched_category = "No searches yet"

# Main statistics
st.subheader("📌 Overall Statistics")

col1, col2, col3 = st.columns(3)

with col1:

    st.metric("Total Documents", total_documents)

with col2:

    st.metric("Total Categories", total_categories)

with col3:

    st.metric("Total Searches", total_searches)

col4, col5 = st.columns(2)

with col4:

    st.metric("Unique Searches", unique_searches)

with col5:

    st.metric(
        "Most Searched Category",
        most_searched_category
    )

# Most searched query
st.subheader("🏆 Most Searched Query")

st.write("Query:", most_searched_query)

st.write("Number of Searches:", most_search_count)

# Document distribution
st.markdown("---")

st.subheader("📚 Document Category Distribution")

st.bar_chart(document_category_counts)

category_table = (
    document_category_counts
    .rename_axis("Category")
    .reset_index(name="Number of Documents")
)

st.dataframe(
    category_table,
    use_container_width=True
)

# Frequently searched queries
st.markdown("---")

st.subheader("🔎 Most Frequently Searched Queries")

if total_searches > 0:

    st.bar_chart(query_counts)

    query_table = (
        query_counts
        .rename_axis("Search Query")
        .reset_index(name="Search Count")
    )

    st.dataframe(
        query_table,
        use_container_width=True
    )

else:

    st.info("No search analytics available yet.")

# Search activity by category
st.markdown("---")

st.subheader("📈 Search Activity by Category")

if total_searches > 0:

    st.bar_chart(category_search_counts)

    category_table_search = (
        category_search_counts
        .rename_axis("Category")
        .reset_index(name="Search Count")
    )

    st.dataframe(
        category_table_search,
        use_container_width=True
    )

else:

    st.info("No category search activity available yet.")

# --------------------------------------------------
# 11. PERMANENT SEARCH HISTORY
# --------------------------------------------------

st.markdown("---")

st.header("🕘 Search History")

if total_searches > 0:

    st.dataframe(
        history_df,
        use_container_width=True,
        hide_index=True
    )

    if st.button("Clear Search History"):

        clear_search_history()

        st.success("Search history deleted successfully!")

        st.rerun()

else:

    st.info("No search history available yet.")

# --------------------------------------------------
# 12. PROJECT INFORMATION
# --------------------------------------------------

st.markdown("---")

st.caption(
    f"Mini Semantic Search Engine | "
    f"Total Documents: {total_documents} | "
    f"Total Searches: {total_searches} | "
    f"Database: SQLite | "
    f"Powered by Sentence Transformers and Streamlit"
)
