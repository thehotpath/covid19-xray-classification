# How to Publish This Project to GitHub

A step-by-step guide to put this project online. Replace `<your-username>` with your
GitHub username everywhere it appears.

---

## Step 0 — One-time setup (only if you've never used Git)

1. **Create a GitHub account** at https://github.com (free).
2. **Install Git:**
   - macOS: open Terminal and run `git --version` — if it's missing, it will prompt you to install. Or download from https://git-scm.com.
   - Windows: download from https://git-scm.com and install with defaults.
3. **Tell Git who you are** (run once):
   ```bash
   git config --global user.name "Jazzelle Bustos"
   git config --global user.email "bustosjazzelle@gmail.com"
   ```

---

## Step 1 — Create an empty repository on GitHub

1. Go to https://github.com/new
2. **Repository name:** `covid19-xray-classification`
3. **Description:** `CNN that classifies chest X-rays as COVID-19, Normal, or Viral Pneumonia.`
4. Choose **Public** (so it shows in your portfolio).
5. **Do NOT** check "Add a README", ".gitignore", or "license" — this project already has them.
6. Click **Create repository**. Leave the page open; you'll need the URL.

---

## Step 2 — Open a terminal in the project folder

```bash
cd path/to/covid19-xray-classification
```
(On macOS you can drag the folder into Terminal after typing `cd `.)

---

## Step 3 — Initialize Git and make the first commit

```bash
git init
git add .
git commit -m "Initial commit: COVID-19 chest X-ray CNN classifier"
```

> The dataset files and trained models are intentionally excluded by `.gitignore`,
> so they won't be uploaded.

---

## Step 4 — Connect to GitHub and push

```bash
git branch -M main
git remote add origin https://github.com/<your-username>/covid19-xray-classification.git
git push -u origin main
```

If prompted to log in, use a **Personal Access Token** as the password
(GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic) →
Generate new token with the `repo` scope). Paste the token when asked for a password.

---

## Step 4 (alternative) — Using the GitHub CLI

If you have the GitHub CLI (`gh`) installed and logged in (`gh auth login`), Steps 1–4
collapse into one command run inside the project folder:

```bash
git init && git add . && git commit -m "Initial commit: COVID-19 chest X-ray CNN classifier"
gh repo create covid19-xray-classification --public --source=. --remote=origin --push
```

---

## Step 5 — Confirm it looks right

1. Refresh your repo page on GitHub — you should see the file tree and the README
   rendered on the front page.
2. Check that the **images appear** in the README (class balance, training curve,
   confusion matrix). They live in `assets/figures/` and are referenced with relative
   paths, so they render automatically on GitHub.
3. Confirm the dataset files are **not** there (that's expected and correct).

---

## Step 6 — Make future updates

After you rerun the notebook and update your real numbers in `docs/results.md` and the
README, push the changes:

```bash
git add .
git commit -m "Add real training results"
git push
```

---

## Optional polish

- **Add topics/tags** on the repo page (gear icon next to "About"): `deep-learning`,
  `cnn`, `tensorflow`, `medical-imaging`, `computer-vision`.
- **Pin the repo** to your GitHub profile so it shows up first.
- **Add the presentation:** drop `covid19project.pdf` into the `reports/` folder, then
  commit and push.
- **License/author:** the `LICENSE` file already lists you as the copyright holder.
