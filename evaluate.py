"""Baholash:  python evaluate.py [--backend local|llm]
Namunalar sonini 1, 2, 3 qilib, test to'plamida natijani solishtiradi."""
import argparse
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
import pandas as pd
from classifier import *

ap = argparse.ArgumentParser(); ap.add_argument("--backend", default="local")
a = ap.parse_args()
ex, test = load_csv("data/examples.csv"), load_csv("data/test.csv")
y = [l for _, l in test]; rows = []
for n in (1, 2, 3):
    clf = make(a.backend, pick_shots(ex, n))
    p = [clf.predict(t)[0] for t, _ in test]
    rows.append((n, len(clf.shots), accuracy_score(y, p), f1_score(y, p, average="macro")))
    last = p
print(f"Rejim: {a.backend}   test tiketlari: {len(test)}\n")
print(f"{'Toifaga namuna':>15} {'Jami':>5} {'Accuracy':>9} {'Macro-F1':>9}")
for n, tot, acc, f1 in rows: print(f"{n:>15} {tot:>5} {acc:>9.3f} {f1:>9.3f}")
print("\n--- 3 ta namuna bo'yicha hisobot ---")
print(classification_report(y, last, digits=3, zero_division=0))
print(pd.DataFrame(confusion_matrix(y, last, labels=CATEGORIES), index=CATEGORIES, columns=CATEGORIES))
