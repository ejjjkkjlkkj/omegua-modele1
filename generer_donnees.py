"""Génère des exemples synthétiques : état d'une fenêtre (liste numérotée) + tâche -> action JSON.

Format d'entrée (texte) :
  Tache : <consigne>
  Elements :
  [0] Button "Enregistrer"
  [1] Edit "Nom"
  ...
  Action :
Sortie attendue : {"action":"click|type|done","index":N,"texte":"..."}
"""
import json
import random
import sys

TYPES = ["Button", "Edit", "Text", "CheckBox", "ComboBox", "MenuItem", "Hyperlink", "Document", "Pane", "Group"]
NOMS = [
    "Enregistrer", "Annuler", "Fermer", "Ouvrir", "Copier", "Coller", "Nom", "Adresse", "Rechercher",
    "Envoyer", "Supprimer", "Valider", "Suivant", "Précédent", "Paramètres", "Aide", "Fichier", "Édition",
    "Titre", "Description", "Email", "Mot de passe", "Ville", "Code postal", "Quitter", "Imprimer",
]
TEXTES = ["Bonjour", "test", "Rapport mensuel", "omegua@example.local", "Paris", "2026"]


def etat(rng: random.Random):
    n = rng.randint(3, 14)
    elems = []
    for _ in range(n):
        elems.append((rng.choice(TYPES), rng.choice(NOMS)))
    return elems


def rendu_etat(elems):
    return "\n".join(f'[{i}] {t} "{nom}"' for i, (t, nom) in enumerate(elems))


def exemple(rng: random.Random):
    elems = etat(rng)
    cas = rng.random()
    if cas < 0.45:
        # Cliquer sur un bouton ciblé
        cibles = [i for i, (t, _) in enumerate(elems) if t in ("Button", "MenuItem", "Hyperlink")]
        if not cibles:
            cibles = list(range(len(elems)))
        i = rng.choice(cibles)
        nom = elems[i][1]
        tache = f"cliquer sur {nom}"
        sortie = {"action": "click", "index": i, "texte": ""}
    elif cas < 0.8:
        # Saisir dans un champ
        cibles = [i for i, (t, _) in enumerate(elems) if t == "Edit"]
        if not cibles:
            cibles = list(range(len(elems)))
        i = rng.choice(cibles)
        nom = elems[i][1]
        texte = rng.choice(TEXTES)
        tache = f"saisir {texte} dans {nom}"
        sortie = {"action": "type", "index": i, "texte": texte}
    else:
        # Tâche déjà terminée : répondre done avec le nom exact d'un élément
        i = rng.randrange(len(elems))
        nom = elems[i][1]
        tache = f"donner le nom de l'élément {i}"
        sortie = {"action": "done", "index": -1, "texte": nom}
    entree = f"Tache : {tache}\nElements :\n{rendu_etat(elems)}\nAction :"
    return {"entree": entree, "sortie": json.dumps(sortie, ensure_ascii=False)}


def main():
    nb = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
    graine = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    chemin = sys.argv[3] if len(sys.argv) > 3 else "donnees.jsonl"
    rng = random.Random(graine)
    with open(chemin, "w", encoding="utf-8") as f:
        for _ in range(nb):
            f.write(json.dumps(exemple(rng), ensure_ascii=False) + "\n")
    print(f"{nb} exemples -> {chemin}")


if __name__ == "__main__":
    main()
