"""Two interchangeable backends. Each exposes predict_proba(texts) and classes."""
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

class Baseline:
    def fit(self, x, y):
        self.pipe = make_pipeline(TfidfVectorizer(ngram_range=(1,2), sublinear_tf=True),
                                  LogisticRegression(C=5, max_iter=2000, class_weight="balanced"))
        self.pipe.fit(x, y)
        self.classes = list(self.pipe.classes_)
        return self

    def predict_proba(self, x):
        return self.pipe.predict_proba(x)

class Transformer:
    name = "distilbert-base-uncased"  # or bert-base-uncased

    def __init__(self, name=None, epochs=2):
        self.name, self.epochs = name or self.name, epochs

    def fit(self, x, y):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        torch.manual_seed(42)
        self.classes = sorted(set(y))
        self.tok = AutoTokenizer.from_pretrained(self.name)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.name, num_labels=len(self.classes))
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(dev).train()
        opt = torch.optim.AdamW(self.model.parameters(), lr=3e-5)
        ids = torch.tensor([self.classes.index(v) for v in y])
        for _ in range(self.epochs):
            for b in torch.randperm(len(x)).split(16):
                enc = self.tok([x[i] for i in b], padding=True, truncation=True, max_length=128, return_tensors="pt")
                loss = self.model(**enc.to(dev), labels=ids[b].to(dev)).loss
                loss.backward(); opt.step(); opt.zero_grad()
        self.model.cpu().eval()
        return self

    def predict_proba(self, x):
        import torch
        out = []
        with torch.no_grad():
            for i in range(0, len(x), 32):
                enc = self.tok(list(x[i:i+32]), padding=True, truncation=True, max_length=128, return_tensors="pt")
                out.append(self.model(**enc).logits.softmax(-1).numpy())
        return np.vstack(out)
