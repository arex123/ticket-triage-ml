# Ticket Triage ML

A local AI-assisted prototype for support teams. Paste a fictional ticket into a web form to see a suggested queue, ranked model scores and a fallback for uncertain predictions. The app recommends a queue. It never changes a live help desk.

## Try three cases

| Message | Suggested queue | What to check |
| --- | --- | --- |
| send my invoice | Billing | The invoice term influences the decision. |
| my account is locked | Access | The UI shows scores for all three classes. |
| unable to authenticate | Manual review | The model misses synonyms it has never seen. |

A delivery team can also try “shipment delayed again”. Compare this with “courier did not come” to see how vocabulary affects routing.

## Run locally

Tested using Python 3.12 and scikit-learn 1.8.0. Use a virtual environment. Installation needs package access. Inference runs locally without API keys.

```bash
git clone https://github.com/arex123/ticket-triage-ml.git
cd ticket-triage-ml
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python app.py evaluate
python app.py
```

On Windows use `py -3.12 -m venv .venv` and `.venv\\Scripts\\Activate.ps1` in PowerShell. Open [the local demo](http://127.0.0.1:8080) and stop it with Ctrl+C. If port 8080 is busy, change the port in app.py and the URL. Open the server URL directly so the browser can call the same-origin API.

## How a ticket moves through the app

1. **index.html** collects text and sends JSON. It disables the submit button during the request and announces results in a live region.
2. **app.py** checks the path, body size, media type, JSON structure and text length.
3. At startup, a scikit-learn pipeline fits TF-IDF features on 24 synthetic training messages. It uses single words and adjacent word pairs after English stop word removal.
4. Logistic regression produces three class scores. If the highest score is below 0.42, the API returns Manual review. This threshold is a demo heuristic. The scores are uncalibrated.
5. The UI renders the suggested route and sorted scores as progress bars. No tickets are stored in a database.

## API contract

`GET /` serves the interface. To classify a ticket, run this in a second terminal while the server is running.

```bash
curl -s http://127.0.0.1:8080/predict -H 'Content-Type: application/json' -d '{"text":"send my invoice"}'
```

Example response from the local model

```json
{
  "route": "Billing",
  "scores": {
    "Billing": 0.4446019800176386,
    "Access": 0.28300885683195454,
    "Delivery": 0.2723891631504067
  }
}
```

Send a JSON object with a nonempty text string of up to 1,000 trimmed characters. The entire body must fit in 8,192 bytes. Invalid requests return 400 with an error message. Unknown GET or POST paths return 404.

## Verification and limitations

The six tests in test_app.py cover queue routing, unseen vocabulary, score normalization, exact training/test overlap, invalid inputs and HTTP responses. Run them before editing the model.

The evaluation command checks 12 separate synthetic examples, four per queue. On the included dataset, **9 were correct, 3 deferred and 0 misrouted**. Coverage was 75%. All nine routed cases were correct in this tiny sample. The classification report counts deferrals as misses, so accuracy over all cases was 75%. Manual review has no true examples in this test set.

The split shares vocabulary and writing style. It cannot establish real-world accuracy. Multi-topic tickets, spelling errors, negation and other languages can cause incorrect suggestions. A high score can still be wrong. Use invented examples only. The development HTTP server has no authentication, TLS, concurrency controls or production hardening. Keep it on localhost.

## Build the next version

- **Frontend** — replace the page with a React and TypeScript review queue. Let an agent override the suggestion and record a reason. Add keyboard navigation and tests for network failures.
- **Backend** — build a Node.js API that calls the Python model. Store predictions and reviewer decisions separately in PostgreSQL. Add request IDs and idempotency keys before retrying writes.
- **ML** — write a larger labeled dataset, reserve a blind test split, and use a separate validation set to compare thresholds. Report routing coverage, errors among accepted cases and recall per queue. Compare character n-grams with the current baseline.
- **Full stack** — add a dashboard for review rates, latency and disagreement by model version. Check that a model outage sends requests to review and never silently assigns a queue.

These are proposed extensions. The current implementation uses plain JavaScript and Python. It does not call an LLM or require a cloud service.
