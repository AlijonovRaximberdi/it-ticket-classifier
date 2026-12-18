"""Interaktiv rejim:  python app.py [--backend local|llm] [--shots 3]"""
import argparse
from classifier import *

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="local", choices=["local", "llm"])
ap.add_argument("--shots", type=int, default=3)
a = ap.parse_args()
clf = make(a.backend, pick_shots(load_csv("data/examples.csv"), a.shots))
print(f"Rejim: {a.backend}, namunalar: toifaga {a.shots} ta. Chiqish: bo'sh qator.")
while True:
    t = input("\nTiket: ").strip()
    if not t: break
    cat, conf = clf.predict(t)
    team = TEAMS[cat] if conf >= 0.6 else "qo'lda saralash (ishonchlilik past)"
    print(f"  Toifa: {cat}   ishonchlilik: {conf}   -> {team}")
