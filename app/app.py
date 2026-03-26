"""
Sample Flask Application — the "target" app that runs through the CI/CD pipeline.
This represents any real microservice whose deployments we want to protect.
"""
from flask import Flask, jsonify, request
import math
import time

app = Flask(__name__)


@app.route("/")
def index():
    return jsonify({"status": "ok", "service": "devops-ai-demo", "version": "1.0.0"})


@app.route("/health")
def health():
    return jsonify({"status": "healthy", "uptime": time.time()})


@app.route("/compute", methods=["POST"])
def compute():
    """A simple computation endpoint used to stress-test the service."""
    data = request.get_json(force=True)
    n = int(data.get("n", 10))
    result = sum(math.factorial(i) for i in range(1, n + 1))
    return jsonify({"n": n, "result": str(result)})


@app.route("/items", methods=["GET"])
def get_items():
    items = [{"id": i, "name": f"item_{i}", "value": i * 3.14} for i in range(1, 6)]
    return jsonify({"items": items, "count": len(items)})


@app.route("/items/<int:item_id>", methods=["GET"])
def get_item(item_id):
    if item_id < 1 or item_id > 100:
        return jsonify({"error": "item not found"}), 404
    return jsonify({"id": item_id, "name": f"item_{item_id}", "value": item_id * 3.14})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
