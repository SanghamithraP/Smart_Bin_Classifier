import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Path targeting strictly the Train folder
train_path = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\split_data\train'

categories = os.listdir(train_path)
data_summary = []

for category in categories:
    folder_path = os.path.join(train_path, category)
    if os.path.isdir(folder_path):
        count = len([f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))])
        data_summary.append({'Category': category, 'Count': count})

# Display table
df = pd.DataFrame(data_summary)
print("\nTraining Set Distribution:")
print(df)

# Plotting the graph
plt.figure(figsize=(10, 6))
sns.barplot(x='Category', y='Count', data=df, palette='viridis')
plt.title('Training Set Class Distribution (Before Augmentation)')
plt.ylabel('Number of Images')
plt.xlabel('Trash Categories')
plt.show()
