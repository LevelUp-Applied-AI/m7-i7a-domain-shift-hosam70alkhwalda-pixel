# Module 7 Week A - Integration Task: Domain-Shift Analysis

Apply your fine-tuned classifier (from Lab 7A, hosted on Hugging Face Hub) to the tech / entertainment news corpus and analyze the domain-shift behavior.

Full instructions: see the **Integration Task 7A guide** linked in TalentLMS.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env       # then edit MODEL_HUB_ID
make smoke                 # CI substitute model on 5-row fixture
make apply                 # your real model on full 1,033-row tech-news corpus
```

## Hugging Face Hub model URL

**https://huggingface.co/Hosamalkhawaldeh/m7-app-review-sentiment**

## Reproducibility

To reproduce `predictions.csv` locally:

```bash
cp .env.example .env       # then edit MODEL_HUB_ID to your HF Hub model ID
pip install -r requirements.txt
make apply
```

This will load the model from the Hub, run inference over all 1,033 articles in the tech / entertainment news corpus, and write `predictions.csv` to the project root.

## What the model was trained on - and why we are applying it here

The model is a fine-tuned `distilbert-base-uncased` checkpoint trained on a corpus of English-language app-store reviews (Google Play and Apple App Store), labeled with three sentiment classes: **negative**, **neutral**, and **positive**. App reviews are typically short, emotionally direct, and strongly polarized - users either praise features or complain about bugs and usability problems. Because of this, the training distribution contains many high-confidence sentiment patterns and relatively limited ambiguity.

This project applies the model to a corpus of 1,033 tech and entertainment news articles in order to study **domain shift**: how a classifier behaves when the inference distribution differs substantially from the training distribution. Unlike app reviews, news articles are longer, third-person, and intentionally balanced in tone. Journalistic writing often mixes positive and negative concepts in the same paragraph - for example, celebrity achievements alongside criminal investigations or awards alongside deaths and misconduct reporting.

The goal is not simply to measure whether the model is "accurate" on news text, but to examine how its confidence calibration, uncertainty behavior, and failure modes change outside the source domain. In particular, this analysis focuses on whether the classifier becomes overconfident, collapses toward particular labels, or struggles with semantically mixed articles involving crime, celebrity culture, and factual reporting.

## Results summary

The model produced **445 negative**, **408 neutral**, and **180 positive** predictions across the 1,033 articles. Unlike the earlier smoke-test behavior, the full three-class classifier preserved meaningful use of the `neutral` class under domain shift.

The confidence distribution suggests the model becomes substantially less certain outside its training domain. The mean predicted probability was **0.628**, the median was **0.599**, only **3.7 %** of predictions exceeded a 0.90 confidence threshold, and approximately **50.5 %** fell below 0.60 probability.

This indicates that the classifier often recognizes ambiguity in out-of-domain text rather than forcing highly confident sentiment assignments.

Detailed analysis, qualitative failure examples, and engineering conclusions are documented in [`domain-shift-analysis.md`](domain-shift-analysis.md).

## Submission

Open a PR from `integration-7a-domain-shift` into `main`.

Paste the PR URL into TalentLMS:
Module 7 -> Integration Task 7A

---

## License

This repository is provided for educational use only. See `LICENSE` for terms.

You may clone and modify this repository for personal learning and practice, and reference code you wrote here in your professional portfolio. Redistribution outside this course is not permitted.