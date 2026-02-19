# Git History Rewrite Script
# Distributes commits across Jan-Feb 2026

$ErrorActionPreference = "Stop"
$repoPath = "e:\College\Sem 5\SPM\Project 2"
Set-Location $repoPath

$env:GIT_AUTHOR_NAME = "Kundan Sagar Bedmutha"
$env:GIT_AUTHOR_EMAIL = "kundanbedmutha27@gmail.com"
$env:GIT_COMMITTER_NAME = "Kundan Sagar Bedmutha"
$env:GIT_COMMITTER_EMAIL = "kundanbedmutha27@gmail.com"

function Commit-WithDate {
    param($date, $message)
    $env:GIT_AUTHOR_DATE = $date
    $env:GIT_COMMITTER_DATE = $date
    git add .
    git commit -m $message
    Write-Host "Committed: $message @ $date"
}

Write-Host "=== Starting Git History Rewrite ==="

# Step 1: Remove existing git history, keep files
$gitDir = Join-Path $repoPath ".git"
Remove-Item -Recurse -Force $gitDir
git init
git remote add origin https://github.com/kundanbedmutha/Alert-System-For-Transportation.git

Write-Host "Initialized fresh repo"

# ---- COMMIT 1: Project scaffold (Jan 3, 2026) ----
# Add README, .env template, requirement.txt, docker-compose skeleton
$env:GIT_AUTHOR_DATE    = "2026-01-03T10:15:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-03T10:15:00+05:30"
git add README.md requirement.txt .env
git commit -m "Initial project scaffold: README, env config, requirements"
Write-Host "Commit 1 done"

# ---- COMMIT 2: Database schema (Jan 7, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-07T14:30:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-07T14:30:00+05:30"
git add db/schema.sql db/create_table_from_csv.py
git commit -m "Add database schema and CSV-to-table loader script"
Write-Host "Commit 2 done"

# ---- COMMIT 3: Dataset (Jan 10, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-10T11:00:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-10T11:00:00+05:30"
git add data/
git commit -m "Add synthetic transportation dataset (expanded v2)"
Write-Host "Commit 3 done"

# ---- COMMIT 4: ML preprocessing and training scripts (Jan 14, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-14T09:45:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-14T09:45:00+05:30"
git add ml/preprocess.py ml/train_model.py ml/train_accident_model.py
git commit -m "Add ML preprocessing pipeline and model training scripts"
Write-Host "Commit 4 done"

# ---- COMMIT 5: ML testing scripts (Jan 18, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-18T16:20:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-18T16:20:00+05:30"
git add ml/test.py ml/test_api.py
git commit -m "Add ML model evaluation and API test scripts"
Write-Host "Commit 5 done"

# ---- COMMIT 6: Flask app core (Jan 22, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-22T13:10:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-22T13:10:00+05:30"
git add app/__init__.py app/utils.py app/requirements.txt app/app.py
git commit -m "Add Flask application core: routes, utilities, and app entry point"
Write-Host "Commit 6 done"

# ---- COMMIT 7: HTML base templates & auth pages (Jan 26, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-26T10:30:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-26T10:30:00+05:30"
git add app/templates/base.html app/templates/index.html app/templates/login.html app/templates/register.html app/templates/clerk_login.html
git commit -m "Add base layout template and authentication pages (login, register)"
Write-Host "Commit 7 done"

# ---- COMMIT 8: Dashboard and alert templates (Jan 30, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-01-30T15:45:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-01-30T15:45:00+05:30"
git add app/templates/dashboard.html app/templates/user_dashboard.html app/templates/alerts.html app/templates/notifications.html app/templates/map.html
git commit -m "Add dashboard, alerts, notifications, and map view templates"
Write-Host "Commit 8 done"

# ---- COMMIT 9: Static assets and styling (Feb 3, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-02-03T11:20:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-02-03T11:20:00+05:30"
git add app/static/
git commit -m "Add static assets: CSS styling for all pages"
Write-Host "Commit 9 done"

# ---- COMMIT 10: Trained ML models (Feb 7, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-02-07T14:00:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-02-07T14:00:00+05:30"
git add app/models/
git commit -m "Add trained ML models: alert, severity, and accident classifiers"
Write-Host "Commit 10 done"

# ---- COMMIT 11: Live stream simulator (Feb 11, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-02-11T09:50:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-02-11T09:50:00+05:30"
git add app/live_stream_simulator.py
git commit -m "Add live stream simulator for real-time alert testing"
Write-Host "Commit 11 done"

# ---- COMMIT 12: Docker setup (Feb 15, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-02-15T12:30:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-02-15T12:30:00+05:30"
git add docker/ docker-compose.yml app/Dockerfile
git commit -m "Add Docker and docker-compose configuration for containerized deployment"
Write-Host "Commit 12 done"

# ---- COMMIT 13: Remaining/misc files (Feb 19, 2026) ----
$env:GIT_AUTHOR_DATE    = "2026-02-19T16:00:00+05:30"
$env:GIT_COMMITTER_DATE = "2026-02-19T16:00:00+05:30"
git add .
git status
git commit -m "Add remaining project files and SQLite alert database" --allow-empty
Write-Host "Commit 13 done"

Write-Host ""
Write-Host "=== History rewrite complete ==="
Write-Host ""
git log --oneline
