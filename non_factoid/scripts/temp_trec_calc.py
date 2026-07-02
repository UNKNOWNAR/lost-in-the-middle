import json
import glob
import os
import numpy as np

def calculate_metrics(k):
    print(f"\n=== Results for k={k} ===")
    
    exclude_list = ["2001908", "2003157", "2003976", "2026150", "2027130", "2027497", "2033470", "2034676", "2040352", "2044323", "2046027", "2051782", "3010623", "3100188", "3100292", "421946", "818583", "2001010", "2005952"]
    
    for cond in range(1, 11):
        eval_file = f"e:/WorkSpace/lostinthemiddle/non_factoid/data/processed/evaluations/k{k}_{cond}_eval.json"
        if not os.path.exists(eval_file):
            continue
            
        with open(eval_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
        vital_scores = []
        okay_scores = []
        
        for qid, qdata in data.items():
            if qid in exclude_list:
                continue
                
            vital_total = qdata.get('total_vital', 0)
            vital_found = qdata.get('covered_vital', 0)
            okay_total = qdata.get('total_okay', 0)
            okay_found = qdata.get('covered_okay', 0)
            
            if vital_total > 0:
                vital_scores.append(vital_found / vital_total)
            
            if okay_total > 0:
                okay_scores.append(okay_found / okay_total)
                
        if vital_scores:
            vital_mean = np.mean(vital_scores) * 100
            okay_mean = np.mean(okay_scores) * 100
            print(f"| k{k}_{cond} | {vital_mean:.2f}% | {okay_mean:.2f}% |")

calculate_metrics(40)
calculate_metrics(60)

