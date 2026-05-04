"""AetherMind-Sovereign :: Main Entry Point"""
import os
import sys
import subprocess

def launch_ui():
    os.environ["STREAMLIT_SERVER_PORT"] = "8503"
    subprocess.run([sys.executable, "-m", "streamlit", "run", "ui/app.py", "--server.headless=true"])

if __name__ == "__main__":
    launch_ui()
