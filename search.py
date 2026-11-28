import sys
import chromadb
from sentence_transformers import SentenceTransformer

MODELE = "paraphrase-multilingual-MiniLM-L12-v2"

question = " ".join(sys.argv[1:])
model = SentenceTransformer(MODELE)
vecteur = model.encode([question], normalize_embeddings=True).tolist()

client = chromadb.PersistentClient(path="chroma_db")
collection = client.get_collection("juridique")
res = collection.query(query_embeddings=vecteur, n_results=3)

print(f"\nQuestion : {question}\n")
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    print(f"[page {meta['page']} | distance {dist:.3f}] {doc}\n")
