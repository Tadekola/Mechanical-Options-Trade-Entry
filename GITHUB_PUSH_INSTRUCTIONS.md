# GitHub Push Instructions

To push this repository to GitHub, you'll need to:

1. Create a Personal Access Token (PAT) on GitHub:
   - Go to GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
   - Generate new token (classic)
   - Give it a name like "Mechanical Options Trade Entry"
   - Select the "repo" scope (full control of private repositories)
   - Click "Generate token" and copy the token

2. Push using your token:
```
git push -u https://<YOUR-USERNAME>:<YOUR-TOKEN>@github.com/Tadekola/Mechanical-Options-Trade-Entry.git master
```

Replace `<YOUR-USERNAME>` with your GitHub username and `<YOUR-TOKEN>` with the token you copied.

## App Summary

This repository contains a Streamlit app for mechanical options trade entry criteria with:

- Live data fetching for volatility metrics (IV, IV Rank, ATR, VIX)
- Term structure gap calculation
- Auto-updating status indicators
- Trade log feature
- Event timing and guardrails

The app is designed to help make systematic trade entry decisions based on predefined volatility and market criteria.
