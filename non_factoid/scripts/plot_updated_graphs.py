import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import os

# Set style
plt.style.use('default')
sns.set_theme(style="whitegrid")

# Data
k40_vital = [60.26, 58.43, 58.67, 57.40, 56.71, 56.07, 57.52, 57.13, 59.25, 56.52]
k40_okay  = [31.73, 26.44, 22.21, 27.97, 26.36, 24.48, 27.79, 26.10, 28.00, 27.78]

k60_vital = [51.45, 49.05, 44.07, 42.40, 43.18, 45.46, 43.00, 43.63, 47.72, 47.52]
k60_okay  = [26.35, 21.22, 18.95, 18.62, 18.92, 20.35, 20.74, 19.47, 21.41, 23.96]

conditions = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
k40_labels = ["1-3", "5-7", "9-11", "13-15", "18-20", "22-24", "26-28", "30-32", "34-36", "38-40"]
k60_labels = ["1-3", "7-9", "14-16", "21-23", "28-30", "35-37", "42-44", "48-50", "54-56", "58-60"]

def create_plot(k, metric_name, data, labels, is_zoomed, output_path, color):
    plt.figure(figsize=(10, 6))
    
    # Plot line
    sns.lineplot(x=conditions, y=data, marker='o', color=color, linewidth=2.5, markersize=8)
    
    # Title and labels
    zoom_text = "(Zoomed Scale)" if is_zoomed else "(Full Scale)"
    plt.title(f"{metric_name} vs Golden Document Position (k={k})\n{zoom_text}", fontsize=14, pad=15)
    plt.xlabel("Golden Document Position", fontsize=12)
    plt.ylabel(f"{metric_name} (%)", fontsize=12)
    
    # X-ticks
    plt.xticks(conditions, labels, rotation=45)
    
    # Y-lim
    if not is_zoomed:
        plt.ylim(0, 100)
    else:
        y_min = max(0, min(data) - 5)
        y_max = min(100, max(data) + 5)
        plt.ylim(y_min, y_max)
        
    plt.tight_layout()
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()

# Generate k=40
base_k40 = "e:/WorkSpace/lostinthemiddle/non_factoid/results/figures/k=40"
create_plot(40, "Vital Recall", k40_vital, k40_labels, False, f"{base_k40}/vital_recall_full.png", "#1f77b4")
create_plot(40, "Vital Recall", k40_vital, k40_labels, True, f"{base_k40}/vital_recall_zoomed.png", "#1f77b4")
create_plot(40, "Okay Recall", k40_okay, k40_labels, False, f"{base_k40}/okay_recall_full.png", "#ff7f0e")
create_plot(40, "Okay Recall", k40_okay, k40_labels, True, f"{base_k40}/okay_recall_zoomed.png", "#ff7f0e")

# Generate k=60
base_k60 = "e:/WorkSpace/lostinthemiddle/non_factoid/results/figures/k=60"
create_plot(60, "Vital Recall", k60_vital, k60_labels, False, f"{base_k60}/vital_recall_full.png", "#1f77b4")
create_plot(60, "Vital Recall", k60_vital, k60_labels, True, f"{base_k60}/vital_recall_zoomed.png", "#1f77b4")
create_plot(60, "Okay Recall", k60_okay, k60_labels, False, f"{base_k60}/okay_recall_full.png", "#ff7f0e")
create_plot(60, "Okay Recall", k60_okay, k60_labels, True, f"{base_k60}/okay_recall_zoomed.png", "#ff7f0e")

print("All 8 graphs generated.")
