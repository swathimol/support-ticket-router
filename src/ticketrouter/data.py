"""Synthetic demo tickets. Replace with real data: text,category,priority,sentiment,group."""
import random
import pandas as pd

ISSUES = {
 "billing": ["I was charged twice for invoice {inv}", "my refund of {amt} has not arrived",
   "the invoice {inv} shows the wrong amount", "please cancel the subscription payment of {amt}",
   "my card was billed after I cancelled", "I need a GST receipt for my last payment",
   "the discount was not applied at checkout", "why did my monthly plan price go up"],
 "technical": ["the app crashes with error {err}", "the dashboard will not load", "the API returns {err} on every request",
   "file upload freezes halfway", "notifications stopped working after the update", "the export button does nothing",
   "sync between my devices is broken", "the website is extremely slow"],
 "account": ["I cannot log in to my account {email}", "the password reset link never arrives",
   "my account got locked", "I want to change the email to {email}", "two factor codes are rejected",
   "please delete my profile and data", "someone else signed in to my account", "I cannot add a teammate to our workspace"],
 "shipping": ["order {order} has not been delivered", "the package for order {order} arrived damaged",
   "I received the wrong item in {order}", "tracking for {order} has not updated", "I need to change the delivery address",
   "the courier marked it delivered but nothing came", "one item is missing from my parcel", "can I return this product"],
}
PRIORITY = {"low": ["No rush.", "Whenever you get a chance.", "Just a minor thing."],
 "medium": ["Please look into this.", "Could you check this week?", ""],
 "high": ["I need this fixed today.", "This is blocking my work.", "Please prioritise this."],
 "urgent": ["URGENT, our business is stopped!", "Emergency, fix this immediately!", "This is critical, we are losing money."]}
SENTIMENT = {"positive": ["Thanks, I love your service.", "Your team has been great so far.", "Appreciate the help!"],
 "neutral": ["Hello,", "Hi team,", ""],
 "negative": ["I am really frustrated.", "This is terrible service.", "Very disappointed."]}

def generate(n=4000, seed=42):
    r = random.Random(seed)
    rows = []
    for _ in range(n):
        cat = r.choice(list(ISSUES)); i = r.randrange(len(ISSUES[cat]))
        pri, sen = r.choice(list(PRIORITY)), r.choice(list(SENTIMENT))
        issue = ISSUES[cat][i].format(inv=f"INV-{r.randint(1000,9999)}", amt=f"Rs {r.randint(100,9000)}",
            err=r.choice(["ERR-500","ERR-403","E1021"]), email=f"user{r.randint(1,99)}@example.com",
            order=f"ORD-{r.randint(10000,99999)}")
        text = " ".join(p for p in [r.choice(SENTIMENT[sen]), issue + ".", r.choice(PRIORITY[pri])] if p)
        rows.append((text, cat, pri, sen, text))
    return pd.DataFrame(rows, columns=["text","category","priority","sentiment","group"])
