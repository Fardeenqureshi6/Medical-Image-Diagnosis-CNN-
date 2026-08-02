Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py --server.headless true
