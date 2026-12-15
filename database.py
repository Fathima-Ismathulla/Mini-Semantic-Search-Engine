
import sqlite3

# Connect to SQLite database
conn = sqlite3.connect("search_history.db")

# Create cursor
cursor = conn.cursor()

# Create search history table
cursor.execute("""
CREATE TABLE IF NOT EXISTS search_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    search_query TEXT NOT NULL,
    category TEXT NOT NULL,
    search_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP
)
""")

# Save changes
conn.commit()

# Close connection
conn.close()

print("SQLite database created successfully!")
print("Search history table created successfully!")
