from utils import fetch_queries, fetch_doc_contents, build_qid_doc_map
from flask import Flask, render_template, request, jsonify
import json
app = Flask(__name__)
import random
random.seed(42)
import os
from flask import request
import argparse

parser = argparse.ArgumentParser()
parser.add_argument(
    "--dataset",
    type=str,
    required=True,
    help="Dataset name (e.g., fira, inex-09, inex-10)"
)
args = parser.parse_args()

def build_item(qid, docid):
    if args.dataset == "fira":
        return {
            "qid": qid,
            "docid": docid,
            "query": queries[qid],
            "doc": docs[docid],
            "dataset": args.dataset
        }
    else:
        return {
            "qid": qid,
            "docid": docid,
            "query": queries[qid]["query"],
            "query_desc": queries[qid]["description"],
            "query_narr": queries[qid]["narrative"],
            "doc": docs[docid],
            "dataset": args.dataset
        }

def build_queue(sampled, queries, docs, dataset):
    queue = []

    for qid in sorted(sampled.keys()):
        for docid in sampled[qid]:
            queue.append(build_item(qid, docid))

    return queue

annotation_path = ""
if args.dataset == "fira":
    query_path = "../data/fira-trec-19-dataset/data/input/trec_dl_2019_doc_queries.tsv"
    doc_path = "../data/fira-trec-19-dataset/data/input/documents.tsv"
    qrel_path = "../data/fira-trec-19-dataset/data/fira-trec19-qrels-snippets.txt"
    annotation_path = "annotations_fira.jsonl"

elif args.dataset == "inex-09":
    query_path = "../data/2009-topics.xml"
    doc_path = "../data/inex-09-rel-docs/"
    qrel_path = "../data/inex2009.qrels"
    annotation_path = "annotations_inex_09.jsonl"

elif args.dataset == "inex-10":
    query_path = "../data/2010-topics.xml"
    doc_path = "../data/inex-10-rel-docs/"
    qrel_path = "../data/inex2010.qrels"
    annotation_path = "annotations_inex_10.jsonl"

sampled_path = f"sampled_{args.dataset}.json"

if os.path.exists(sampled_path):
    print("Loading sampled set from file...")
    with open(sampled_path) as f:
        sampled = json.load(f)
else:
    print("Creating sampled set...")
    sampled, TOTAL_DOCS = build_qid_doc_map(qrel_path, args.dataset, 20)

    with open(sampled_path, "w") as f:
        json.dump(sampled, f)

    print("Sampled set saved!")

TOTAL_DOCS = sum(len(v) for v in sampled.values())

# sampled, TOTAL_DOCS = build_qid_doc_map(qrel_path, args.dataset, 20)

docs = fetch_doc_contents(doc_path, args.dataset)
queries = fetch_queries(query_path, args.dataset)

queue = build_queue(sampled, queries, docs, args.dataset)

def build_index_map(queue):
    return {(item["qid"], item["docid"]): i for i, item in enumerate(queue)}

def get_user_annotations(user, path):
    annotated = set()
    try:
        with open(path) as f:
            for line in f:
                obj = json.loads(line)
                if obj.get("user") == user:
                    annotated.add((obj["qid"], obj["docid"]))
    except FileNotFoundError:
        pass
    return annotated
    
index_map = build_index_map(queue)

def compute_remaining_for_query(user, qid):
    annotated = get_user_annotations(user, annotation_path)
    annotated_docs = {d for (q, d) in annotated if q == qid}

    total = len(sampled.get(qid, []))   
    return total - len(annotated_docs)

def get_next_item(user):
    annotated = get_user_annotations(user, annotation_path)

    for item in queue:
        if (item["qid"], item["docid"]) not in annotated:
            return item

    return None

def compute_progress_for_query(user, qid):
    annotated = get_user_annotations(user, annotation_path)
    valid_docs = set(sampled.get(qid, []))

    annotated_docs = {
        d for (q, d) in annotated
        if q == qid and d in valid_docs
    }
    # annotated_docs = {d for (q, d) in annotated if q == qid}

    done = len(annotated_docs)
    total = len(valid_docs)

    # total = len(sampled[qid])

    return done, total

def already_done(user, qid, docid):
    annotated = get_user_annotations(user, annotation_path)
    return (qid, docid) in annotated

@app.route("/")
def index():
    user = request.args.get("user")  # optional
    if not user:
        user = "default"

    item = get_next_item(user)

    if item is None:
        return "All annotations done!"

    done, total = compute_progress_for_query(user, item["qid"])

    return render_template(
        "index.html",
        data=item,
        user=user,
        remaining=total-done,
        done=done,          
        total=total
    )

@app.route("/submit", methods=["POST"])
def submit():
    payload = request.json
    user = payload["user"]
    qid = payload["qid"]
    docid = payload["docid"]

    # save
    if not already_done(user, qid, docid):
        with open(annotation_path, "a") as f:
            f.write(json.dumps(payload) + "\n")

    # next item
    next_item = get_next_item(user)

    if next_item is None:
        return jsonify({"status": "done"})

    done, total = compute_progress_for_query(user, next_item["qid"])
    return jsonify({
        "status": "next",
        "data": next_item,
        "remaining": total - done,
        "done": done,
        "total": total
    })

# jump to specific query
@app.route("/start_from_qid", methods=["POST"])
def start_from_qid():
    data = request.json
    qid = data["qid"]
    user = data["user"]

    if qid not in sampled:
        return jsonify({"error": "QID not found"})

    docs_for_qid = sampled[qid]
    annotated = get_user_annotations(user, annotation_path)

    for docid in docs_for_qid:
        if (qid, docid) not in annotated:

            item = build_item(qid, docid)
            done, total = compute_progress_for_query(user, qid)

            return jsonify({
                "status": "ok",
                "data": item,
                "remaining": total - done - 1,
                "done": done,
                "total": total
            })

    return jsonify({"error": "All docs for this QID already annotated"})

# get stats
@app.route("/stats")
def stats():
    return jsonify({
        "total_docs": TOTAL_DOCS,
        "total_queries": len(sampled)
    })

if __name__ == "__main__":
    app.run(debug=True)