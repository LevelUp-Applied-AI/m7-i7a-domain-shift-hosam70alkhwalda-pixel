# Domain-Shift Analysis: App-Review Sentiment Classifier on Tech / Entertainment News

## Prediction distribution

Unlike the earlier smoke-test behavior, the full model preserves all three sentiment classes on the news corpus. However, the distribution still reflects strong domain mismatch: the classifier leans heavily toward negative and neutral labels, while positive predictions become relatively rare.

| Label    | Count | Proportion |
|----------|-------|------------|
| negative |   445 |     43.1 % |
| neutral  |   408 |     39.5 % |
| positive |   180 |     17.4 % |
| **Total**| **1,033** | **100 %** |

The large neutral share is actually encouraging under domain shift. Unlike app reviews, news prose is often factual, descriptive, and emotionally restrained, so a healthy sentiment model should produce many neutral predictions. At the same time, the relatively low positive rate suggests the classifier becomes conservative outside its training domain and defaults toward safer labels when emotional polarity is ambiguous.

---

## Confidence distribution

| Statistic | Value |
|-----------|-------|
| Mean predicted probability | 0.628 |
| Median predicted probability | 0.599 |
| Proportion > 0.90 | 3.7 % (38 / 1,033) |
| Proportion < 0.60 | 50.5 % (522 / 1,033) |

The confidence distribution is dramatically different from the behavior observed during smoke testing with the substitute binary model. Here, the fine-tuned three-class classifier appears substantially less certain under domain shift. Half the corpus falls below 0.60 confidence, while only a small fraction exceeds 0.90. This suggests the model partially recognizes that the input distribution differs from its training environment.

From a calibration perspective, this behavior is healthier than extreme overconfidence. The model often hesitates near the decision boundary instead of collapsing into highly confident but obviously incorrect predictions. However, the uncertainty is still not fully reliable: some semantically difficult articles remain confidently misclassified, especially when celebrity prestige language or achievement-related vocabulary appears near negative events.

---

## Five qualitative examples

### Example 1 — Celebrity prestige weakens negative interpretation

**Article:** NEWS_0003  
**Excerpt:** *"When filmmaker Roman Polanski was arrested Saturday in Switzerland, he was on his way to accept an award for Lifetime Achievement at the Zurich Film Festival..."*  
**Predicted label:** POSITIVE — 0.61

**Interpretation:** Suspicious. The article concerns a criminal arrest, yet the prediction shifts toward positive because the opening sentence foregrounds "award" and "Lifetime Achievement." Compared with the earlier overconfident behavior, the lower confidence here is important: the model appears uncertain rather than blindly certain. This suggests partial calibration transfer under domain shift, but the lexical association between prestige language and positivity still biases the prediction.

---

### Example 2 — Mixed signals create unstable classification

**Article:** NEWS_0213  
**Excerpt:** *"An Oscar-winning songwriter was indicted on charges of sexually assaulting women..."*  
**Predicted label:** NEUTRAL — 0.54

**Interpretation:** This is one of the more interesting domain-shift cases because the model no longer commits strongly to a positive label. "Oscar-winning" acts as a positive trigger, while "indicted" and "sexually assaulting" strongly pull negative. Instead of collapsing into a confident error, the classifier lands near the decision boundary. The result is not fully correct, but the uncertainty itself is meaningful and operationally useful.

---

### Example 3 — Obituary triggers balanced uncertainty

**Article:** NEWS_0038  
**Excerpt:** *"Actor Ricardo Montalban, star of the hit TV series 'Fantasy Island,' died Wednesday in Los Angeles..."*  
**Predicted label:** NEGATIVE — 0.50

**Interpretation:** This is effectively a coin flip and one of the most believable outputs in the corpus. Obituaries naturally contain conflicting sentiment cues: accomplishments and praise appear alongside death announcements. The model's hesitation reflects genuine ambiguity rather than pathological confidence. This example supports the idea that the classifier partially recognizes out-of-domain uncertainty.

---

### Example 4 — Strong positive achievement language generalizes well

**Article:** NEWS_0652  
**Excerpt:** *"Three scientists won the Nobel Prize in physics on Tuesday for two breakthroughs that led to two major underpinnings of the digital age..."*  
**Predicted label:** POSITIVE — 0.91

**Interpretation:** Reasonable and directionally correct. Words like "won," "Nobel Prize," and "breakthroughs" carry consistent positive sentiment across both app reviews and news reporting. Unlike the celebrity-crime examples, there is no competing negative context. This demonstrates that the model can generalize successfully when the semantic structure of the article aligns with the emotional patterns seen during training.

---

### Example 5 — Celebrity misconduct article remains difficult

**Article:** NEWS_0355  
**Excerpt:** *"Singer Chris Brown, sought by Los Angeles police after an alleged domestic violence incident, turned himself in Sunday..."*  
**Predicted label:** NEUTRAL — 0.57

**Interpretation:** The model no longer produces the catastrophic high-confidence false positive seen in earlier experiments, but it still struggles to interpret celebrity misconduct reporting correctly. The entertainer identity introduces positive lexical associations, while "domestic violence" pushes negative. Instead of confidently choosing one side, the classifier hedges. This is a safer failure mode operationally, but it still reveals that the model lacks robust semantic understanding of news events.

---

## Engineering judgment

I would still not ship this model to production for tech or entertainment news sentiment classification, but the reason is now more nuanced than simple overconfidence. The updated results show that the classifier partially recognizes domain mismatch: confidence scores are substantially lower, more than half the corpus falls below 0.60 probability, and the model frequently defaults to neutral predictions when the sentiment signal is unclear. From a calibration perspective, this is healthier behavior than confidently forcing polarity on every article.

However, the remaining failure modes are still operationally risky. Articles involving crime, sexual assault, celebrity misconduct, and death continue to confuse the classifier because the training distribution taught it strong associations between celebrity language, achievement terms, and positive sentiment. Although the model now hedges instead of producing extreme 0.99-confidence errors, it still cannot reliably distinguish factual reporting from genuinely positive coverage. In production, even moderately confident false positives on sensitive stories could create reputational harm if articles are surfaced as "positive news." Confidence thresholding would help more here than in the earlier overconfident setting — rejecting predictions below 0.70 would filter a large portion of uncertain outputs — but this would also discard much of the corpus and reduce system usefulness. A production-ready solution would require retraining on labeled news data, explicit calibration evaluation, and dedicated holdout testing on crime, death, and misconduct reporting before deployment.