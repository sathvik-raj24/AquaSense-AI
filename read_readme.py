
from docx import Document

file_path = "data/raw/README.docx"

doc = Document(file_path)

print("DATASET DOCUMENTATION\n")

for paragraph in doc.paragraphs:
    if paragraph.text.strip():
        print(paragraph.text)

for table in doc.tables:
    for row in table.rows:
        print(" | ".join(cell.text for cell in row.cells))
