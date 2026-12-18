# IT-tiketlarni few-shot tasniflovchi (mini loyiha)

Tiket matnini 8 toifadan biriga ajratadi va mas'ul jamoani ko'rsatadi.
Toifalar: NETWORK, ACCOUNT_ACCESS, SOFTWARE, HARDWARE, EMAIL, ACCESS_REQUEST, SECURITY, OTHER.

## Ishga tushirish
    pip install -r requirements.txt
    python evaluate.py          # sifatni o'lchash (1, 2, 3 namuna bilan)
    python app.py               # tiketni qo'lda kiritib sinash

## Rejimlar
- `local` (standart): internet va API kerak emas. Har toifaning namunalari bilan TF-IDF o'xshashligi.
- `llm`: LLM few-shot. `export ANTHROPIC_API_KEY=...` qilib, `python evaluate.py --backend llm`.

## Fayllar
- data/examples.csv: few-shot namunalar (toifaga 3 tadan, jami 24)
- data/test.csv: test tiketlari (toifaga 6 tadan, jami 48), namunalarda yo'q
- classifier.py: tasniflagichlar; evaluate.py: baholash; app.py: interaktiv rejim

## Natija (local rejim, 48 test tiketi)
| Toifaga namuna | Accuracy | Macro-F1 |
|---|---|---|
| 1 | 0.583 | 0.585 |
| 2 | 0.667 | 0.659 |
| 3 | 0.729 | 0.720 |

Namunalar ko'paygani sayin sifat oshadi: few-shot g'oyasining isboti.
