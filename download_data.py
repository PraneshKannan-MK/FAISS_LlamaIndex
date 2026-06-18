"""
download_data.py
Run this once to clone the basecamp/handbook repo into the ./data folder.
Requires: git installed on your system
"""

import subprocess
import shutil
import os

DATA_DIR = "./data"
REPO_URL = "https://github.com/basecamp/handbook.git"
CLONE_DIR = "./handbook_temp"

def download():
    print("📥 Cloning basecamp/handbook from GitHub...")

    # Clone to temp folder
    if os.path.exists(CLONE_DIR):
        shutil.rmtree(CLONE_DIR)

    subprocess.run(["git", "clone", "--depth=1", REPO_URL, CLONE_DIR], check=True)

    # Move only .md files to data/
    os.makedirs(DATA_DIR, exist_ok=True)
    copied = 0
    for fname in os.listdir(CLONE_DIR):
        if fname.endswith(".md") and fname != "README.md":
            src = os.path.join(CLONE_DIR, fname)
            dst = os.path.join(DATA_DIR, fname)
            shutil.copy(src, dst)
            print(f"  ✅ {fname}")
            copied += 1

    # Cleanup temp
    shutil.rmtree(CLONE_DIR)

    print(f"\n🎉 Done! {copied} policy files saved to {DATA_DIR}/")
    print("👉 Now run: python ingest.py")

if __name__ == "__main__":
    download()
