import matplotlib.pyplot as plt
import pandas as pd

# Load data
data = pd.read_csv('trainset.csv')

# Identify your target variables
# iloc[:, 16] is Y1, iloc[:, 17] is Y2
Y1 = data.iloc[:, 16]
Y2 = data.iloc[:, 17]

# Identify your feature columns (A through N are columns 2 to 15)
# It is better to get the actual column names from the dataframe
feature_cols = data.columns[2:16] 

for col_name in feature_cols:
    # Create a new figure for each pair of plots
    plt.figure(figsize=(12, 4))
    
    # Subplot 1: Variable vs Y1
    plt.subplot(1, 2, 1)
    # Use data[col_name] to get the actual numbers, not just the string name
    plt.scatter(data[col_name], Y1, alpha=0.5, color='blue')
    plt.title(f'Relationship: {col_name} vs Y1')
    plt.xlabel(col_name)
    plt.ylabel('Y1')
    
    # Subplot 2: Variable vs Y2
    plt.subplot(1, 2, 2)
    plt.scatter(data[col_name], Y2, alpha=0.5, color='red')
    plt.title(f'Relationship: {col_name} vs Y2')
    plt.xlabel(col_name)
    plt.ylabel('Y2')

    plt.tight_layout()

    plt.savefig(f'plots_{col_name}_plot.png', dpi=300, bbox_inches='tight')
    plt.show()