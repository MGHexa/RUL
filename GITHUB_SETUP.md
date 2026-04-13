# GitHub Repository Setup Guide for NASA C-MAPSS RUL Project

## 📁 Repository Contents

This repository contains:
- `rul_pipeline.py` - Main ML pipeline script
- `README.md` - Project documentation
- `requirements.txt` - Python dependencies
- `.gitignore` - Git ignore rules
- Data files: `train_FD00x.txt`, `test_FD00x.txt`, `RUL_FD00x.txt` (x=1-4)
- Generated visualizations: `sensor_*.png`, `rul_predictions_*.png`

## 🚀 Step-by-Step GitHub Setup

### 1. Install Git (if not installed)
Download and install Git from: https://git-scm.com/download/win

### 2. Configure Git (First time only)
```bash
git config --global user.name "Your Name"
git config --global user.email "your.email@example.com"
```

### 3. Initialize Repository
```bash
cd "c:\Users\mateu\OneDrive\Desktop\PracaNasa\REPO"
git init
git add .
git commit -m "Initial commit: NASA C-MAPSS RUL prediction pipeline"
```

### 4. Create GitHub Repository
1. Go to https://github.com/new
2. **Repository name**: `nasa-cmapss-rul-prediction`
3. **Description**: `RUL prediction system for NASA turbofan engines using C-MAPSS dataset`
4. Choose **Public** (recommended for academic projects)
5. **DO NOT** initialize with README, .gitignore, or license
6. Click "Create repository"

### 5. Connect and Push to GitHub
After creating the repository, you'll see these commands. Run them:

```bash
git remote add origin https://github.com/YOUR_USERNAME/nasa-cmapss-rul-prediction.git
git branch -M main
git push -u origin main
```

**Replace `YOUR_USERNAME` with your actual GitHub username.**

### 6. Verify
- Visit: `https://github.com/YOUR_USERNAME/nasa-cmapss-rul-prediction`
- You should see all files from the REPO folder

## 📦 Repository Size

**Total files**: ~25 files
**Data size**: ~2-3 MB (text files)
**Images**: ~500 KB (PNG visualizations)

## 🔧 Usage

After cloning the repository:

```bash
pip install -r requirements.txt
python rul_pipeline.py
```

## 📝 Notes

- All data files and generated visualizations are included
- The repository is ready for academic sharing and collaboration
- Consider the data license terms for commercial use

## 🆘 Troubleshooting

**"git not found"**
- Install Git and restart terminal

**"Permission denied"**
- Use your GitHub username/password
- Or set up SSH keys for easier authentication

**Large files**
- The data files are small text files, should upload fine
- If issues, consider using Git LFS for large files

---

**Need help?** Check the GitHub documentation or create an issue in the repository!