import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import json
import os

# Apply a premium dark theme
plt.style.use('dark_background')
sns.set_theme(style="dark", palette="husl")

def generate_visuals():
    print("Loading training data for visualization...")
    try:
        df = pd.read_csv('a:/UPI/upi_realtime_monitoring/training_data.csv')
        
        # 1. Histogram of Transaction Amounts (Fraud vs Normal)
        plt.figure(figsize=(14, 7), facecolor='#0f172a')
        ax = plt.gca()
        ax.set_facecolor('#0f172a')
        
        # Filter for better visualization (focus on the lower range where overlap happens)
        plot_df = df[df['amount'] < 4000]
        
        sns.histplot(data=plot_df[plot_df['is_anomaly'] == 0], x='amount', 
                     color='#22d3ee', label='Normal Transactions', kde=True, bins=50, alpha=0.6)
        sns.histplot(data=plot_df[plot_df['is_anomaly'] == 1], x='amount', 
                     color='#f43f5e', label='Fraudulent Anomalies', kde=True, bins=40, alpha=0.8)
        
        plt.title('DISTRIBUTION ANALYSIS: Normal vs. Anomaly Transactions', fontsize=18, fontweight='bold', color='#f8fafc', pad=20)
        plt.xlabel('Transaction Amount (INR)', fontsize=12, color='#94a3b8')
        plt.ylabel('Frequency', fontsize=12, color='#94a3b8')
        plt.legend(frameon=True, facecolor='#1e293b', edgecolor='none')
        plt.grid(color='white', alpha=0.05)
        
        plt.tight_layout()
        save_path = 'a:/UPI/upi_realtime_monitoring/upi_histogram.png'
        plt.savefig(save_path, dpi=300)
        print(f"Success! Histogram saved to {save_path}")
        
    except Exception as e:
        print(f"Error during visualization: {e}")

def compare_models():
    print("Generating Multi-Model Comparison Chart...")
    try:
        with open('a:/UPI/upi_realtime_monitoring/model_benchmarks.json', 'r') as f:
            benchmarks = json.load(f)
        
        models = list(benchmarks.keys())
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score']
        
        # Prepare data for plotting
        data = []
        for model in models:
            for metric in metrics:
                data.append({
                    'Model': model,
                    'Metric': metric,
                    'Score': benchmarks[model][metric] * 100
                })
        
        plot_df = pd.DataFrame(data)

        plt.figure(figsize=(15, 8), facecolor='#0f172a')
        ax = plt.gca()
        ax.set_facecolor('#0f172a')

        # Create grouped bar chart
        sns.barplot(data=plot_df, x='Metric', y='Score', hue='Model', palette='viridis')

        plt.title('SMARTSHIELD AI BENCHMARKS: 4-Way Model Comparison', fontsize=20, fontweight='bold', color='#f8fafc', pad=30)
        plt.ylabel('Performance Score (%)', fontsize=14, color='#94a3b8')
        plt.xlabel('', fontsize=12)
        plt.ylim(95, 101) # Ultra-zoom to show the precision differences
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', frameon=True, facecolor='#1e293b', edgecolor='none')
        plt.grid(axis='y', color='white', alpha=0.05)
        
        # Styling ticks
        plt.xticks(fontsize=12, color='#f8fafc', fontweight='bold')
        plt.yticks(fontsize=10, color='#94a3b8')

        plt.tight_layout()
        plt.savefig('a:/UPI/upi_realtime_monitoring/model_comparison.png', dpi=300)
        print("Success! Multi-model comparison chart saved to a:/UPI/upi_realtime_monitoring/model_comparison.png")
        
    except Exception as e:
        print(f"Error generating comparison chart: {e}")

if __name__ == "__main__":
    generate_visuals()
    compare_models()
    import json # In case it was missed in the replacement scope
