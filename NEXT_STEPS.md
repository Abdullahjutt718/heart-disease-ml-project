# Finishing steps (do these on your own machine)

These four steps are the difference between "a project that sits in a folder"
and "a project you can genuinely put on your profile." Do them in this order.

---

## 1. Swap in the real dataset (~10 minutes)

1. Go to Kaggle and search **"Heart Disease UCI"** (or the UCI ML Repository,
   dataset name "Heart Disease").
2. Download the CSV. Make sure it has these 14 columns (rename if needed):
   `age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, target`
3. Replace `data/heart.csv` in this project with the downloaded file.
4. Re-run:
   ```bash
   python train_model.py
   ```
5. Open `results/metrics.md` — these are now your **real, citable numbers**.
   Copy the updated table into the README's Results section, replacing the
   synthetic one.

Do not skip this. Citing synthetic-data accuracy as if it were real is the
one thing that would actively hurt you if a reviewer asked a follow-up
question about the numbers.

## 2. Push to GitHub

```bash
cd heart-disease-ml-project
git init
git add .
git commit -m "Heart disease risk prediction: multi-model comparison + Streamlit app"
```

Then on github.com: create a new repository (no README/license, since you
already have them), and run the two commands it shows you, e.g.:

```bash
git remote add origin https://github.com/<your-username>/heart-disease-ml-project.git
git branch -M main
git push -u origin main
```

Tip: if you keep working on it (real dataset, tuning, deploy link), make a
few separate small commits over the next days instead of one giant commit —
an organic-looking history is more credible than one dump, and it's also
just a better habit for real projects.

## 3. Deploy the Streamlit app (free, ~5 minutes)

1. Go to [share.streamlit.io](https://share.streamlit.io) and sign in with
   your GitHub account.
2. Click "New app", pick this repo, branch `main`, main file `app.py`.
3. Deploy. You'll get a public URL like
   `https://your-app-name.streamlit.app`.
4. Paste that URL into the README's "Live demo" section and push again.

A live link matters a lot — it's the difference between someone reading
about your project and someone actually clicking a button and using it.

## 4. Write your own reflection

Fill in the "What I learned building this" section in the README yourself,
using the prompts already there. This is the one part I genuinely can't do
for you well — it needs to be in your own voice, and reviewers can tell.

## 5. One-line blurb for your resume / application

Use this as a starting point, then personalize it:

> Built an end-to-end machine learning pipeline predicting heart disease
> risk from patient clinical data, comparing five classification models
> (Logistic Regression, Random Forest, Gradient Boosting, SVM, KNN) with
> cross-validation and ROC-AUC evaluation, and deployed an interactive
> prediction tool with Streamlit. [live link]

---

## Reality check

A single project — even a well-built one — is one data point in a US
university application. Grades, essays, recommendation letters, and
sustained interest (not just one polished repo) carry more weight overall.
This project is worth including and worth being able to talk about
confidently in an interview or essay — but treat it as one strong piece of
a bigger picture, not the whole picture.
