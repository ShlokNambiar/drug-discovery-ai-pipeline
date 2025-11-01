@echo off
REM Complete Drug Discovery Pipeline Execution Script (Windows)
REM This script runs the entire pipeline from training to evaluation

echo ==========================================
echo AI-Driven Drug Discovery Pipeline
echo ==========================================
echo.

REM Configuration
set CONFIG=config.yaml
set DEVICE=cuda
set BINDING_EPOCHS=100
set ADMET_EPOCHS=80

REM Check if config exists
if not exist %CONFIG% (
    echo Error: Configuration file %CONFIG% not found!
    exit /b 1
)

REM Step 1: Train Binding Affinity Model
echo Step 1: Training Binding Affinity Model
echo ==========================================
python train_binding_affinity.py --config %CONFIG% --device %DEVICE% --epochs %BINDING_EPOCHS%

if errorlevel 1 (
    echo Error: Binding affinity training failed!
    exit /b 1
)

echo.
echo [32m✓ Binding affinity model training completed[0m
echo.

REM Step 2: Train ADMET Model
echo Step 2: Training ADMET Model
echo ==========================================
python train_admet.py --config %CONFIG% --device %DEVICE% --epochs %ADMET_EPOCHS%

if errorlevel 1 (
    echo Error: ADMET training failed!
    exit /b 1
)

echo.
echo [32m✓ ADMET model training completed[0m
echo.

REM Step 3: Evaluate and Rank Candidates
echo Step 3: Evaluating Models and Ranking Candidates
echo ==========================================
python evaluate.py --config %CONFIG% --device %DEVICE% --output ranked_candidates.csv

if errorlevel 1 (
    echo Error: Evaluation failed!
    exit /b 1
)

echo.
echo [32m✓ Evaluation completed[0m
echo.

REM Step 4: Summary
echo ==========================================
echo Pipeline Completed Successfully!
echo ==========================================
echo.
echo Results saved to: ranked_candidates.csv
echo.
echo To launch the interactive dashboard, run:
echo   streamlit run app/streamlit_app.py
echo.

pause

