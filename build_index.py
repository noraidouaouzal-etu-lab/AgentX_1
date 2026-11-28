import re
import sys
import pymupdf
import chromadb
from sentence_transformers import SentenceTransformer

MODELE = "paraphrase-multilingual-MiniLM-L12-v2"

chemin = sys.argv[1]
doc = pymupdf.open(chemin)

chunks, metas, ids = [], [], []
for numero, page in enumerate(doc, start=1):
    texte = page.get_text()
    for morceau in re.split(r"(?=Article \d+)", texte):
        morceau = " ".join(morceau.split())
        if morceau.startswith("Article"):
            chunks.append(morceau)
            metas.append({"source": chemin, "page": numero})
            ids.append(f"{numero}-{len(chunks)}")

print(f"{len(chunks)} morceaux extraits")

model = SentenceTransformer(MODELE)
embeddings = model.encode(chunks, normalize_embeddings=True).tolist()

client = chromadb.PersistentClient(path="chroma_db")
try:
    client.delete_collection("juridique")
except Exception:
    pass
collection = client.create_collection("juridique")
collection.add(ids=ids, documents=chunks, embeddings=embeddings, metadatas=metas)
print(f"{collection.count()} morceaux stockes dans chroma_db")
