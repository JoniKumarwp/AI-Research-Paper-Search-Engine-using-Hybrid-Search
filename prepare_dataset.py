import pandas as pd

# Original downloaded dataset
input_file = "arxiv_ai_papers.csv"

# Clean dataset for the app
output_file = "ai_papers.csv"

# Load dataset
df = pd.read_csv(input_file)

print("Original rows:", len(df))
print("Original columns:")
print(df.columns)

# Rename your dataset columns
df = df.rename(columns={
    "summary": "abstract",
    "categorie": "categories",
    "primary_published": "published",
    "pdf_url": "url"
})

print("Columns after rename:")
print(df.columns)

# Required columns
required_columns = ["title", "abstract", "authors", "categories"]

for col in required_columns:
    if col not in df.columns:
        print(f"Missing column: {col}")
        exit()

# Keep useful columns
final_columns = ["title", "abstract", "authors", "categories"]

optional_columns = [
    "published",
    "updated",
    "doi",
    "url",
    "entry_id",
    "journal_r",
    "comment"
]

for col in optional_columns:
    if col in df.columns:
        final_columns.append(col)

df = df[final_columns]

# Fill empty values
df = df.fillna("")

# Remove rows with empty title or abstract
df = df[df["title"].astype(str).str.strip() != ""]
df = df[df["abstract"].astype(str).str.strip() != ""]

# Use 3000 rows for faster app
df = df.head(500)

print("Final rows:", len(df))

# Save cleaned dataset
df.to_csv(output_file, index=False, encoding="utf-8")

print("Clean dataset created successfully!")
print("Saved as:", output_file)