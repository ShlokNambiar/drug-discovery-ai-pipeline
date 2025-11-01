@echo off
echo ============================================================
echo AI Drug Discovery Pipeline - Demo Launcher
echo ============================================================
echo.
echo This will launch the interactive demo application.
echo.
echo Features:
echo - Drug-Target Binding Affinity Prediction
echo - Molecular Visualization
echo - Model Performance Metrics
echo - Real-World Use Cases
echo.
echo ============================================================
echo.

echo Starting Streamlit demo...
echo.
echo The app will open in your browser at: http://localhost:8501
echo.
echo Press Ctrl+C to stop the server.
echo.

venv\Scripts\streamlit.exe run demo_app.py

pause

