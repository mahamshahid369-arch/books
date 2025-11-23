from sentence_transformers import SentenceTransformer
from pymongo import MongoClient
import numpy as np
import re

with open(r"C:\Users\Maham\Downloads\pride_and_prejudice.txt","r",encoding="utf-8") as f:
    book_text = f.read()

chapters = re.split(r'Chapter \d+', book_text, flags=re.IGNORECASE)[1:]

model = SentenceTransformer('all-MiniLM-L6-v2')
client = MongoClient("mongodb://localhost:27017/")
collection = client.books.books
collection.delete_many({"title":"Pride and Prejudice"})

for chap_idx, chapter in enumerate(chapters,1):
    sentences = [s.strip() for s in chapter.split('.') if s.strip()]
    embeddings = model.encode(sentences, normalize_embeddings=True)
    for i,(s,e) in enumerate(zip(sentences,embeddings)):
        collection.insert_one({
            "title":"Pride and Prejudice",
            "chapter":chap_idx,
            "index":i,
            "sentence":s,
            "embedding":e.tolist()
        })

query_emb = model.encode(["It is a truth universally acknowledged"], normalize_embeddings=True)[0]
docs = list(collection.find({"title":"Pride and Prejudice"}))
all_embeddings = np.array([d['embedding'] for d in docs])
all_sentences = [d['sentence'] for d in docs]

scores = [np.dot(query_emb,e) for e in all_embeddings]
top = np.argsort(scores)[-3:][::-1]

for idx in top:
    print(f"{scores[idx]:.4f} → {all_sentences[idx]}")



