import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import glob
from PIL import Image
import seaborn as sns
# 1. Set the root path (using your specific local path)
base_path = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\dataset-resized'

# 2. Get list of all categories (folders)
categories = os.listdir(base_path)
print(f"Categories found: {categories}")

# 3. Inspect counts for each category
data_summary = []
for category in categories:
    folder_path = os.path.join(base_path, category)
    if os.path.isdir(folder_path):
        # Count only files (not subfolders)
        count = len([f for f in os.listdir(folder_path) if os.path.isfile(os.path.join(folder_path, f))])
        data_summary.append({'Category': category, 'Count': count})

# 4. Display the summary as a Table
df = pd.DataFrame(data_summary)
print(df)

# 5. Visualize the Distribution
plt.figure(figsize=(10, 6))
sns.barplot(x='Category', y='Count', data=df, palette='viridis')
plt.title('TrashNet Class Distribution')
plt.show()
