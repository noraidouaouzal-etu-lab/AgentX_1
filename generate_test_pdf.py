import pymupdf

articles = [
    "Article 1 : Le present contrat est conclu entre le bailleur et le locataire pour une duree de trois ans a compter de la signature.",
    "Article 2 : Le locataire s'engage a payer le loyer avant le cinq de chaque mois. Tout retard de plus de quinze jours ouvre droit a une mise en demeure.",
    "Article 3 : Le depot de garantie est fixe a deux mois de loyer. Il est restitue dans un delai de deux mois apres la remise des cles.",
    "Article 4 : Le bailleur peut resilier le contrat en cas de non-paiement du loyer, apres une mise en demeure restee sans effet pendant trente jours.",
    "Article 5 : Le locataire peut resilier le contrat a tout moment en respectant un preavis de trois mois, notifie par lettre recommandee.",
    "Article 6 : Les travaux d'entretien courant sont a la charge du locataire. Les grosses reparations incombent au bailleur.",
]

doc = pymupdf.open()
for p in range(3):
    page = doc.new_page()
    texte = "TEXTE FICTIF DE TEST - Page " + str(p + 1) + "\n\n"
    texte += articles[2 * p] + "\n\n" + articles[2 * p + 1]
    page.insert_textbox(pymupdf.Rect(50, 50, 545, 790), texte, fontsize=12, fontname="helv")

doc.save("data/test_juridique.pdf")
print("PDF cree : data/test_juridique.pdf")
