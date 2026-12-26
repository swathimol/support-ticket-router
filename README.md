# Support Ticket Router
Classifies category, priority and sentiment, extracts entities, and escalates to a person when unsure.

`ticket -> [TF-IDF+LR | DistilBERT/BERT] x3 + regex/BERT NER -> confidence rules -> queue or human-triage`

## Quickstart (Python 3.10+)
```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m ticketrouter.train
uvicorn ticketrouter.api:app
```
Demo: http://localhost:8000 · API docs: http://localhost:8000/docs
```bash
curl -X POST localhost:8000/v1/tickets/route -H "Content-Type: application/json" \
  -d '{"text":"Order ORD-12345 has not been delivered. I need this fixed today."}'
```
Docker: `docker build -t ticket-router . && docker run -p 8000:8000 ticket-router`

## Compare with DistilBERT / BERT
```bash
pip install -e ".[bert]"
python -m ticketrouter.train --backend distilbert   # or bert; GPU recommended
python -m ticketrouter.compare
MODEL_PATH=models/distilbert.joblib uvicorn ticketrouter.api:app
```
`USE_BERT_NER=1` adds person, organisation and location entities. `API_KEY=...` protects the POST routes.

## Escalation
A ticket goes to `human-triage` if category or priority confidence is below its threshold, or priority is urgent.
Thresholds are the lowest value reaching 95% accuracy on validation (searched from 0.60; 0.95 if none does).

## Results on the synthetic data
| model | task | accuracy | macro F1 | coverage | auto accuracy | ms/ticket |
|---|---|---|---|---|---|---|
| baseline | category | 1.000 | 1.000 | 1.000 | 1.000 | 1.7 |
| baseline | priority | 1.000 | 1.000 | 1.000 | 1.000 | 1.7 |
| baseline | sentiment | 1.000 | 1.000 | 1.000 | 1.000 | 1.7 |

**These scores do not predict real performance.** The data is template-generated, so train and test share wording.
When whole issue phrasings were held out, baseline category accuracy fell to about 0.20 (chance is 0.25).
Real labelled tickets are required. The DistilBERT/BERT rows appear after you train them.
Train on your own labels with `--data tickets.csv` (columns: text,category,priority,sentiment, optional group).
Category names must match the queues in `router.py`.

## Before production
Use real labelled data, check probability calibration, add rate limiting, TLS and monitoring, and version model files.

## Push to GitHub
Create an empty repository on GitHub, then:
```bash
git init -b main && git add . && git commit -m "Initial commit"
git remote add origin https://github.com/<you>/support-ticket-router.git
git push -u origin main
```


<img width="538" height="415" alt="image" src="https://github.com/user-attachments/assets/66c10dbd-fdb7-45b0-9a8b-10d2139b6849" />

<img width="467" height="407" alt="image" src="https://github.com/user-attachments/assets/6581a74c-6f35-4d5a-843e-b843b63a869a" />
<img width="515" height="408" alt="image" src="https://github.com/user-attachments/assets/3d2b547a-cfae-4ce8-8e64-b4e7da21962c" />
<img width="495" height="395" alt="image" src="https://github.com/user-attachments/assets/55533946-2167-4c32-ae66-4beea41252bc" />
