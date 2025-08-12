# GitHub Push Steps

## 1. Create GitHub Repository (Already Done)
- Repository is at: https://github.com/Tadekola/Mechanical-Options-Trade-Entry

## 2. Add Additional Files (Optional)
You might want to add:
- .gitignore file for Python
- requirements.txt for dependencies

## 3. Push Commands
Run these commands in PowerShell:

```powershell
# Add .gitignore (optional)
Invoke-WebRequest -Uri "https://raw.githubusercontent.com/github/gitignore/main/Python.gitignore" -OutFile ".gitignore"
git add .gitignore

# Create simple requirements.txt
@"
streamlit>=1.48.0
yfinance>=0.2.65
pandas
numpy
"@ | Out-File -FilePath "requirements.txt"
git add requirements.txt

# Add GitHub instructions to git (optional)
git add GITHUB_PUSH_INSTRUCTIONS.md

# Commit additional files
git commit -m "Add requirements.txt and .gitignore"

# Method 1: Push with credentials prompt
git push -u origin master

# Method 2: Use GitHub CLI (if installed)
# gh auth login
# gh repo set-default https://github.com/Tadekola/Mechanical-Options-Trade-Entry
# git push -u origin master

# Method 3: Use SSH (if configured)
# git remote set-url origin git@github.com:Tadekola/Mechanical-Options-Trade-Entry.git
# git push -u origin master
```

## 4. Troubleshooting
If you encounter authentication issues:

1. Create a Personal Access Token (PAT):
   - Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
   - Generate a new token with "repo" scope
   - Copy the token

2. Push using the token directly:
```
git push -u https://YOUR-USERNAME:YOUR-TOKEN@github.com/Tadekola/Mechanical-Options-Trade-Entry.git master
```
