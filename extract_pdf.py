import sys
import pymupdf

chemin = sys.argv[1]
doc = pymupdf.open(chemin)

print(f"Fichier : {chemin}")
print(f"Nombre de pages : {len(doc)}")

for numero, page in enumerate(doc, start=1):
    if numero > 3:
        break
    texte = page.get_text()
    print(f"\n--- Page {numero} : {len(texte)} caracteres ---")
    print(texte[:300])
