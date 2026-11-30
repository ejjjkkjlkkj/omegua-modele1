"""Évalue un modèle entraîné : génère l'action JSON pour des exemples inédits et mesure la justesse.

Usage : python evaluer.py --modele run/modele_final.pt --donnees test.jsonl
"""
import argparse
import json

import torch

from entrainer import FIN, SEP, Modele


def generer(modele, stoi, itos, entree, ctx, max_car=120):
    ids = [stoi[c] for c in entree + SEP if c in stoi]
    sortie = []
    with torch.no_grad():
        for _ in range(max_car):
            x = torch.tensor([ids[-ctx:]])
            prochain = int(modele(x)[0, -1].argmax())
            c = itos[prochain]
            if (entree + SEP + "".join(sortie) + c).endswith(FIN):
                break
            ids.append(prochain)
            sortie.append(c)
    texte = "".join(sortie)
    return texte.split(FIN)[0]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modele", default="run/modele_final.pt")
    p.add_argument("--donnees", default="test.jsonl")
    p.add_argument("--n", type=int, default=300)
    a = p.parse_args()

    etat = torch.load(a.modele, map_location="cpu")
    caracteres = etat["vocab"]
    stoi = {c: i for i, c in enumerate(caracteres)}
    itos = {i: c for c, i in stoi.items()}
    modele = Modele(len(caracteres), ctx=etat["ctx"])
    modele.load_state_dict(etat["modele"])
    modele.eval()

    exemples = []
    with open(a.donnees, encoding="utf-8") as f:
        for i, ligne in enumerate(f):
            if i >= a.n:
                break
            exemples.append(json.loads(ligne))

    ok_json = ok_exact = 0
    for ex in exemples:
        sortie = generer(modele, stoi, itos, ex["entree"], etat["ctx"])
        try:
            obtenu = json.loads(sortie)
            ok_json += 1
            if obtenu == json.loads(ex["sortie"]):
                ok_exact += 1
        except json.JSONDecodeError:
            pass
    n = len(exemples)
    print(f"JSON valide : {ok_json}/{n} ({100 * ok_json / n:.1f} %)")
    print(f"Action exacte : {ok_exact}/{n} ({100 * ok_exact / n:.1f} %)")


if __name__ == "__main__":
    main()
