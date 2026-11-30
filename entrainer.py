"""Petit transformer caractère-par-caractère, entraînement CPU reprenable.

Usage :
  python entrainer.py --donnees donnees.jsonl --sortie run --minutes 5
Reprend automatiquement depuis run/dernier.pt s'il existe (utile pour la limite de 6 h de GitHub Actions).
"""
import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn as nn
from torch.nn import functional as F

SEP = "\n<<SORTIE>>\n"
FIN = "\n<<FIN>>"


class Modele(nn.Module):
    def __init__(self, vocab, ctx=256, d=128, couches=4, tetes=4):
        super().__init__()
        self.ctx = ctx
        self.emb = nn.Embedding(vocab, d)
        self.pos = nn.Embedding(ctx, d)
        bloc = nn.TransformerEncoderLayer(d, tetes, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.corps = nn.TransformerEncoder(bloc, couches)
        self.norme = nn.LayerNorm(d)
        self.tete = nn.Linear(d, vocab, bias=False)
        masque = torch.triu(torch.full((ctx, ctx), float("-inf")), diagonal=1)
        self.register_buffer("masque", masque, persistent=False)

    def forward(self, x):
        t = x.size(1)
        h = self.emb(x) + self.pos(torch.arange(t, device=x.device))[None]
        h = self.corps(h, mask=self.masque[:t, :t])
        return self.tete(self.norme(h))


def charger(chemin):
    exemples = []
    with open(chemin, encoding="utf-8") as f:
        for ligne in f:
            o = json.loads(ligne)
            exemples.append(o["entree"] + SEP + o["sortie"] + FIN)
    return exemples


def vocabulaire(textes):
    caracteres = sorted(set("".join(textes)))
    stoi = {c: i for i, c in enumerate(caracteres)}
    return caracteres, stoi


def lot(textes, stoi, taille, ctx, rng):
    xs, ys = [], []
    for _ in range(taille):
        t = rng.choice(textes)
        ids = [stoi[c] for c in t if c in stoi]
        ids = ids[: ctx + 1]
        if len(ids) < ctx + 1:
            ids = ids + [0] * (ctx + 1 - len(ids))
        xs.append(ids[:-1])
        ys.append(ids[1:])
    return torch.tensor(xs), torch.tensor(ys)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--donnees", default="donnees.jsonl")
    p.add_argument("--sortie", default="run")
    p.add_argument("--minutes", type=float, default=5.0)
    p.add_argument("--lot", type=int, default=32)
    p.add_argument("--ctx", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--graine", type=int, default=0)
    a = p.parse_args()

    torch.manual_seed(a.graine)
    rng = random.Random(a.graine)
    os.makedirs(a.sortie, exist_ok=True)
    textes = charger(a.donnees)
    caracteres, stoi = vocabulaire(textes)
    with open(os.path.join(a.sortie, "vocab.json"), "w", encoding="utf-8") as f:
        json.dump(caracteres, f, ensure_ascii=False)

    modele = Modele(len(caracteres), ctx=a.ctx)
    opt = torch.optim.AdamW(modele.parameters(), lr=a.lr, weight_decay=0.01)
    pas = 0
    point = os.path.join(a.sortie, "dernier.pt")
    if os.path.exists(point):
        etat = torch.load(point, map_location="cpu")
        modele.load_state_dict(etat["modele"])
        opt.load_state_dict(etat["opt"])
        pas = etat["pas"]
        print(f"reprise au pas {pas}")

    nb_params = sum(p.numel() for p in modele.parameters())
    print(f"parametres : {nb_params:,}  vocabulaire : {len(caracteres)}  exemples : {len(textes)}")
    limite = time.time() + a.minutes * 60
    perte_moy = None
    modele.train()
    while time.time() < limite:
        x, y = lot(textes, stoi, a.lot, a.ctx, rng)
        logits = modele(x)
        perte = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), ignore_index=0)
        opt.zero_grad()
        perte.backward()
        torch.nn.utils.clip_grad_norm_(modele.parameters(), 1.0)
        opt.step()
        pas += 1
        perte_moy = perte.item() if perte_moy is None else 0.98 * perte_moy + 0.02 * perte.item()
        if pas % 200 == 0:
            print(f"pas {pas}  perte {perte_moy:.4f}  (ppl {math.exp(perte_moy):.2f})")
        if pas % 500 == 0:
            torch.save({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)

    torch.save({"modele": modele.state_dict(), "opt": opt.state_dict(), "pas": pas}, point)
    torch.save({"modele": modele.state_dict(), "vocab": caracteres, "ctx": a.ctx}, os.path.join(a.sortie, "modele_final.pt"))
    print(f"termine au pas {pas}, perte moyenne {perte_moy:.4f}")


if __name__ == "__main__":
    main()
