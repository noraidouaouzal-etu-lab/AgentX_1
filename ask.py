import os
import sys
from dotenv import load_dotenv
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai

load_dotenv()
sys.stdout.reconfigure(errors="replace")

MODELE_EMB = "paraphrase-multilingual-MiniLM-L12-v2"
MODELE_LLM = os.getenv("GEMINI_MODEL", "gemini-3.5-flash")
SEUIL = 1.05
N_RESULTATS = 3

question = " ".join(sys.argv[1:])

# 1. Retrouver les articles les plus proches
embedder = SentenceTransformer(MODELE_EMB)
vecteur = embedder.encode([question], normalize_embeddings=True).tolist()
collection = chromadb.PersistentClient(path="chroma_db").get_collection("juridique")
res = collection.query(query_embeddings=vecteur, n_results=N_RESULTATS)

passages = []
for doc, meta, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0]):
    if dist <= SEUIL:
        passages.append((doc, meta["page"], dist))

print(f"\nQuestion : {question}\n")

if not passages:
    print("Aucun passage assez pertinent dans la base. Je ne peux pas repondre.")
    sys.exit(0)

print("Passages retenus :")
for doc, page, dist in passages:
    print(f"  - page {page} | distance {dist:.3f} | {doc[:70]}...")

# 2. Construire le prompt avec uniquement ces passages
contexte = "\n".join(f"[page {page}] {doc}" for doc, page, dist in passages)
prompt = f"""Tu es un assistant juridique. Reponds a la question en francais, en
t'appuyant UNIQUEMENT sur les extraits ci-dessous. Cite l'article utilise
(par exemple : Article 3). Si les extraits ne permettent pas de repondre,
dis-le clairement et n'invente rien.

EXTRAITS :
{contexte}

QUESTION : {question}

REPONSE :"""

# 3. Generer la reponse
client = genai.Client()
reponse = client.models.generate_content(model=MODELE_LLM, contents=prompt)
print("\nReponse :\n")
print(reponse.text)