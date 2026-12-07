"""Reset the demo to its starting state through the public API: remove every ingested demo sample and clear the
interaction history of one or all users. Needs the server running.

    python scripts/reset_demo.py [--base http://localhost:8000] [--password demo1234] [--forget leo,farah | --forget all]
"""
import argparse
import json
import sys
from pathlib import Path

import requests

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="http://localhost:8000")
ap.add_argument("--password", default="demo1234")
ap.add_argument("--forget", default="")
a = ap.parse_args()


def login(user: str) -> dict:
    r = requests.post(a.base + "/api/auth/login", json={"username": user, "password": a.password})
    r.raise_for_status()
    return {"Authorization": "Bearer " + r.json()["access_token"]}


admin = login("admin")
items = requests.get(a.base + "/api/demo/samples", headers=admin).json()["items"]
n = sum(requests.post(a.base + f"/api/demo/samples/{i['id']}/remove", headers=admin).ok for i in items if i["ingested"])
print(f"removed {n} ingested sample(s)")
users = json.loads((Path(__file__).resolve().parents[1] / "data/demo/users.json").read_text())
users = users if isinstance(users, list) else users.get("users", users)
names = [u["username"] for u in users if u["username"] != "admin"] if a.forget == "all" else [x for x in a.forget.split(",") if x]
for u in names:
    requests.delete(a.base + "/api/me/history", headers=login(u)).raise_for_status()
print("cleared history for", ", ".join(names) or "nobody")
