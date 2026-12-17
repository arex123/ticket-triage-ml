"""Local demo only. Run with python app.py or python app.py evaluate."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path
import sys
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.pipeline import make_pipeline

TRAIN = {
    "Billing": ["double charge on card", "invoice is missing", "charged twice for my plan",
                "billing address is wrong", "please refund my payment", "subscription payment failed",
                "need receipt for subscription", "card declined at checkout"],
    "Access": ["password reset link expired", "cannot log in", "account locked after login",
               "forgot password", "verification code never arrived", "login error on mobile",
               "cannot sign in with email", "two factor code invalid"],
    "Delivery": ["order has not arrived", "where is my parcel", "tracking link broken",
                 "package delayed in transit", "delivery address change", "shipment is late",
                 "tracking number missing", "order marked delivered but missing"]
}
TEST = {
    "Billing": ["send my invoice", "refund a duplicate charge", "my card payment failed", "renewal costs too much"],
    "Access": ["my login is blocked", "send a password reset", "account is locked", "unable to authenticate"],
    "Delivery": ["can I track my parcel", "shipment delayed again", "my package is missing", "courier did not come"]
}


def pairs(data):
    return [(text, label) for label, examples in data.items() for text in examples]


texts, labels = zip(*pairs(TRAIN))
model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), stop_words="english"),
                      LogisticRegression(max_iter=500, random_state=42)).fit(texts, labels)


def predict(text):
    if not isinstance(text, str) or not 1 <= len(text.strip()) <= 1000:
        raise ValueError("Enter 1 to 1000 characters.")
    scores = model.predict_proba([text])[0]
    ranked = sorted(zip(model.classes_, scores.tolist()), key=lambda x: -x[1])
    return {"route": ranked[0][0] if ranked[0][1] >= 0.42 else "Manual review",
            "scores": dict(ranked)}


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, obj):
        html = isinstance(obj, bytes)
        body = obj if html else json.dumps(obj).encode()
        self.send_response(status)
        self.send_header("Content-Type", ("text/html" if html else "application/json") + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            return self.reply(200, Path(__file__).with_name("index.html").read_bytes())
        self.reply(404, {"error": "Unknown path"})

    def do_POST(self):
        if self.path != "/predict":
            return self.reply(404, {"error": "Unknown path"})
        try:
            n = int(self.headers.get("Content-Length", "0"))
            if not 0 < n <= 8192 or self.headers.get_content_type() != "application/json":
                raise ValueError()
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                raise ValueError()
            self.reply(200, predict(data.get("text")))
        except (ValueError, RecursionError):
            self.reply(400, {"error": "Send JSON with text of 1 to 1000 characters."})


if __name__ == "__main__":
    if sys.argv[1:] == ["evaluate"]:
        X, y = zip(*pairs(TEST))
        print(classification_report(y, [predict(x)["route"] for x in X], zero_division=0))
        for x in X:
            print(predict(x)["route"], "-", x)
    else:
        print("Open http://127.0.0.1:8080", flush=True)
        HTTPServer(("127.0.0.1", 8080), Handler).serve_forever()
