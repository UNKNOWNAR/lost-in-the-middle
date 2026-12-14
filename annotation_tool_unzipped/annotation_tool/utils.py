import random
from collections import defaultdict
import xml.etree.ElementTree as ET
import os
import math
""" For now dataset parameter is dummy 
    Mainly change dataset parameter for inex 09 and inex 10
"""
def fetch_queries(query_path, dataset):
    """ Fetch queries from .tsv file"""
    qid_query_map = {}
    
    if dataset == "fira":
        with open(query_path) as query_file:
            for line in query_file:
                qid, query = line.rstrip("\n").split("\t", 1)
                qid_query_map[qid] = query

    elif dataset == "inex-09" or dataset == "inex-10":
        tree = ET.parse(query_path)
        root = tree.getroot()

        for query in root.findall("topic"):
            qid = query.get('id')
            query_text = query.find('title').text
            query_desc = query.find('description').text
            query_narrat = query.find('narrative').text

            qid_query_map[qid] = {
                "query": query_text,
                "description": query_desc,
                "narrative": query_narrat
            }

    return qid_query_map

def fetch_doc_contents(document_path, dataset):
    doc_contents = {}
    if dataset == "fira":
        with open(document_path) as f:
            next(f)
            doc_contents = dict(line.rstrip("\n").split("\t", 1) for line in f)
    elif dataset == "inex-09" or dataset == "inex-10":
        for fname in os.listdir(document_path):
            if fname.endswith(".txt"):
                doc_id = os.path.splitext(fname)[0]   # "1.txt" -> "1"
                with open(os.path.join(document_path, fname), "r", encoding="utf-8") as f:
                    content = f.read()
                    # Basic cleanup for XML converted text
                    import re
                    content = re.sub(r'\n{3,}', '\n\n', content)
                    doc_contents[doc_id] = content.strip()

    return doc_contents

def build_qid_doc_map(qrel_path, dataset, sample_k=20, seed=42):
    random.seed(seed)

    qid_docs = defaultdict(set)

    if dataset == "fira": 
        with open(qrel_path) as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 4:
                    continue

                qid, _, docid, grade = parts
                grade = int(grade)

                if grade in {2, 3}:
                    base_docid = docid
                    qid_docs[qid].add(base_docid)

        # sample 50 per query
        sampled = {}
        for qid, docs in qid_docs.items():
            docs = list(docs)
            # if len(docs) > sample_k:
            docs = random.sample(docs, min(sample_k, len(docs)))
            sampled[qid] = docs

        total = sum(len(v) for v in sampled.values())

    elif dataset == "inex-09" or dataset == "inex-10":
        with open(qrel_path) as f:
            for line in f:
                parts = line.strip().split()
                qid = parts[0]
                docid = parts[2]
                rel_chunk = int(parts[3])

                if rel_chunk == 0:
                    continue
                
                qid_docs[qid].add(docid)
                # sample 50 per query
        
        sampled = {}

        for qid, docs in qid_docs.items():
            docs = list(docs)
            n = len(docs)

            if n < 20:
                sampled[qid] = docs
            else:
                # maximum 20 documents
                k = min(20, max(1, math.ceil(0.10 * n)))    # 10%
                sampled[qid] = random.sample(docs, k)

        total = sum(len(v) for v in sampled.values())
    print(f"Total number of snippets to be annotated {total}")
    return sampled, total
