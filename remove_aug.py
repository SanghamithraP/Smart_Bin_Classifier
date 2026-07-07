import os
# Path to your main dataset folder
dataset_path = r'C:\Users\Sanghamithra\Downloads\trashnet dataset\dataset-resized'

def cleanup_augmented_files(directory):
    if not os.path.exists(directory):
        print(f"Error: The folder '{directory}' was not found.")
        return

    deleted_count = 0
    
    # os.walk travels through every subfolder (glass, paper, trash, etc.)
    for root, dirs, files in os.walk(directory):
        for filename in files:
            # Check if "aug" is part of the filename
            if "aug" in filename.lower():
                file_path = os.path.join(root, filename)
                try:
                    os.remove(file_path)
                    print(f"Removed: {filename}")
                    deleted_count += 1
                except Exception as e:
                    print(f"Could not delete {filename}: {e}")
                    
    print("-" * 30)
    print(f"Cleanup complete! Total 'aug' files deleted: {deleted_count}")
    print("Your dataset is now 'pure' and ready for splitting.")

if __name__ == "__main__":
    cleanup_augmented_files(dataset_path)
