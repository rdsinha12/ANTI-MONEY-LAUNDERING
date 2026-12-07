@echo off
REM Start or continue the REDUCED research run (configs\research_reduced.yaml).
REM Double-click this file, or run it from a Command Prompt. Safe to stop with Ctrl+C at any time.
REM If Miniconda is not installed in %USERPROFILE%\miniconda3, change CONDA_ROOT below.
set "CONDA_ROOT=%USERPROFILE%\miniconda3"
call "%CONDA_ROOT%\Scripts\activate.bat" aml_research || (echo Could not activate the aml_research environment & pause & exit /b 1)
cd /d "%~dp0.."
if exist "results\reduced\run_manifest.json" (
    python -m aml_pipeline resume --config configs\research_reduced.yaml %*
) else (
    python -m aml_pipeline run --config configs\research_reduced.yaml --yes %*
)
if not defined NOPAUSE pause
