@echo off
cd /d "%~dp0"
echo Starting Brain Tumor MRI Classifier & Segmentation App...
echo Open http://localhost:8501 in your browser once loaded.
"%~dp0brain_tumor_env\Scripts\python.exe" -m streamlit run app/app.py --server.port 8501
pause
