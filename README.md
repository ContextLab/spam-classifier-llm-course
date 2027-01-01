# Assignment 2: Advanced SPAM Classifier with Multi-Method Comparison

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 1, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

How does your email program know what's spam? In this assignment you'll build several spam classifiers (using both traditional machine learning and neural networks), and compare how accurate, fast, and large they are. Then you'll read through their mistakes, try to fool them, and think through what it would take to use them on real email.

Getting a high score on this dataset turns out to be pretty easy, so most of what you'll learn will come from figuring out *why* your classifiers work, and what they still get wrong.

I designed this to be about a week of work, and you'll have a bit longer than that to do it (January 22 to February 1). That assumes you're using AI tools to help you write your code, so that you can spend most of your time on the analysis.

## Learning Objectives

By the end of this assignment, you will be able to:

- Build a complete text classification pipeline, from designing features through choosing a model to deploy
- Compare traditional and neural approaches to the same task
- Evaluate classifiers using several different metrics
- Analyze a model's errors systematically, and use them to debug it
- Test a model the way an adversary would
- Choose between models by weighing their performance against their speed and size

---

## Dataset

The dataset ([`training.zip`](training.zip)) has two folders of plain text files, with one email per file:

- **spam/**: 12,956 spam emails
- **ham/**: 12,331 legitimate ("ham") emails

Much of the ham was sent or received by people at Enron (a large energy company) around 2000 and 2001. The spam comes from other places, and a lot of it looks like it's a few years newer. That means your classifiers might learn shortcuts, like the word "enron" or the year, that wouldn't help with anybody else's email. Keep an eye out for those when you look at which features matter! Here are a few things to know before you start designing features:

- Somebody has already preprocessed the emails. The text is all lowercase (other than the word "Subject:" at the start of each email), and there are spaces around most of the punctuation marks.
- There aren't any headers other than the subject line, so you can't tell who sent an email or which servers it passed through. (Some of the emails do have forwarded messages in them, though.)
- 1,848 of the emails are exact copies of other emails in the dataset. Remove the duplicates *before* you split up your data. Otherwise some of your test emails will also be in your training data, and your scores will look better than they should.

There's also a second file, [`unseen_emails.zip`](unseen_emails.zip), with 2,000 emails that don't have labels. You'll [classify those](#classifying-the-unseen-emails) once your classifiers are working.

You may split the data however you like (e.g., train/validation/test), but always test on emails that you didn't use for training. Consider using stratified splits, so that each set has about the same proportion of spam.

You may also add emails from [other spam datasets](#other-datasets-optional), as long as you cite your sources. If you do, check whether the classes are still balanced, and handle any imbalance appropriately. Please don't use any datasets with emails from Enron, since they might include some of the unseen emails.

### Try It First

There isn't a spam demo, but two of my other demos will give you some intuitions before you start:

- The [sentiment demo](https://context-lab.com/llm-course/demos/sentiment/) is a text classifier too (it sorts text into positive and negative, rather than spam and ham). Type "This movie was terrible." and look at how each word votes in the Naive Bayes box. Then change it to "This movie was terr1ble." What happened to that word's vote? Next, try "The movie was good." Why does Naive Bayes get it wrong?
- In the [tokenization demo](https://context-lab.com/llm-course/demos/tokenization/), type "viagra v1agra money m0ney" and look at how BERT cuts up each word. What might that mean for a spammer who swaps characters?

---

## Part 1: Classifiers (40 points)

You'll train two traditional classifiers and one neural one, and then build an ensemble that combines all three.

### Traditional ML Baseline (15 points)

Implement **two** of these:

- **Naive Bayes** with TF-IDF features
- **Support Vector Machine (SVM)** with TF-IDF features (`LinearSVC` is much faster than `SVC` here. It gives scores rather than probabilities, but you can use `decision_function` for the ROC curves.)
- **Logistic Regression** with engineered features
- **Random Forest** with custom feature extraction

For each one, tell me what you chose and why:

- Your features (e.g., TF-IDF parameters, n-grams, custom features)
- Your preprocessing (e.g., stemming, or removing stop words)
- Your hyperparameters. Compare at least some of the possible settings, rather than only using the defaults.

For example, your TF-IDF vectors could use unigrams, bigrams, or trigrams. Custom features could include the length of the email, the number of URLs, exclamation marks, or dollar signs, or phrases that show up in a lot of spam (e.g., "click here" or "free money"). Character-level features can catch disguised words.

### Neural/Transformer-Based Model (15 points)

Implement at least one of these:

- **Fine-tuned DistilBERT** (I'd recommend this one, since it's faster to train)
- **Fine-tuned BERT** (e.g., `bert-base-uncased`)
- **RoBERTa** or another transformer variant
- **Custom neural architecture** (LSTM/GRU with embeddings)

If you're using a pre-trained model, you'll need to fine-tune it on this dataset (using it "off the shelf" isn't enough). In your notebook:

- Report your learning rate, number of epochs, and batch size
- Decide what to do about long emails (i.e., how to truncate or pad them), and explain your choice
- Check for overfitting by keeping track of both the training and validation loss. Curves are nice for this, but a table of numbers is fine too.

### Ensemble Method (10 points)

Combine the predictions of your three classifiers. For example, you could use:

- **Voting** (a majority vote or weighted average)
- **Stacking** (training another classifier on the outputs of your models). Train it on their predictions for emails that they weren't trained on, like your validation set.
- **A cascade** (using a fast classifier first, and only sending the emails that it isn't sure about to a slower one)

Describe your strategy. Then run the ensemble and each of the individual models on the same emails, and compare how they do. If the ensemble doesn't come out on top, that's OK! Your individual models will probably be so good that there isn't much left to improve.

### Deliverables for Part 1
- Working code for all four classifiers (including the ensemble)
- For each one, its architecture and features, how you chose its hyperparameters, and how you trained it

---

## Part 2: Evaluation (25 points)

Report all of the following for each classifier (including the ensemble).

### Quantitative Metrics (15 points)

- **Accuracy**: How many emails did it classify correctly?
- **Precision**: Of the emails it called spam, how many really are?
- **Recall**: Of the actual spam, how much did it catch?
- **F1 Score**: The harmonic mean of precision and recall
- **AUC-ROC**: The area under the receiver operating characteristic curve
- **Confusion Matrix**: A figure showing the true positives, false positives, true negatives, and false negatives

### Classifying the Unseen Emails

I've held back 2,000 emails, so that we can see how your best classifier does on emails that neither of us used to build it. They're in [`unseen_emails.zip`](unseen_emails.zip), and none of them are in `training.zip`. I haven't told you which ones are spam!

Choose the classifier that you think is best (based on your own tests), and use it to give each unseen email a score. Higher scores should mean that the email is more likely to be spam. Then pass your scores to the `print_unseen_ranks` function in your notebook. It prints a long line of numbers, which I'll use to work out your AUC. Please leave that line in your saved notebook.

You'll see your AUC when you get your grade back. Before then, tell me how well you expect to do, and why. Here's roughly what the numbers mean:

- **Minimum acceptable**: AUC > 0.85
- **Good performance**: AUC > 0.92
- **Excellent performance**: AUC > 0.96

If your AUC on the unseen emails is below 0.85, none of the three pieces of Part 1 can earn a "B" (even if everything else is there). The same is true if your ranks are missing.

### Computational Efficiency (5 points)

- **Training time**: How long did it take to train on your full training set?
- **Inference time**: On average, how long does it take to classify one email?
- **Model size**: How much memory does the saved model take up?
- **Throughput**: How many emails can it classify per second?

What are you trading off when you choose one model over another?

### Statistical Significance (5 points)

- Use **cross-validation** (at least 5-fold) to see how much each model's performance varies. Report the means, standard deviations, and confidence intervals across folds.
- Use **statistical tests** to find out whether one model reliably does better than another

Cross-validating a neural model means training it five times, which can take a while. If you'd rather cross-validate only your traditional models, that's OK too, as long as you explain why.

### Deliverables for Part 2
- **One comparison table**, with all of the metrics for all of your classifiers
- A confusion matrix for each classifier, and a figure with all of their ROC curves
- Your ranks for the unseen emails, and how well you expect to do
- Your efficiency measurements, cross-validation, and statistical tests

---

## Part 3: Error Analysis (20 points)

### Systematic Error Categorization

1. **Find some mistakes**: Read through at least 20 misclassified emails (from any of your models), with about 10 false positives and 10 false negatives. If there aren't 10 of one kind, look at all of those, and make up the difference with the other kind. If your models made fewer than 20 mistakes in total, just look at all of them. Show me the relevant part of each email, rather than printing the whole thing (some of them are very long!).
2. **Categorize them**: Sort the mistakes into patterns. For example, false positives (ham that was classified as spam) might include promotional emails or newsletters, and false negatives (spam that slipped through) might include sophisticated phishing.
3. **Look for what they have in common** (e.g., words that show up in both spam and ham, short emails with little context, unusual formatting, or text that isn't in English).

### Comparative Error Analysis

- Do different models make different mistakes?
- Are neural models better than traditional ones at catching certain types of spam?
- Where does the ensemble help the most (if it helps)?

### Feature Importance Analysis

- For your traditional models, which features matter most? (Use the feature coefficients, or [SHAP](https://shap.readthedocs.io/) values, which estimate how much each feature contributed to a prediction.)
- For your neural model, use attention visualization (which words does the model focus on?) or probing classifiers (small classifiers that you train on the model's internal representations, to see what information is in there)
- Which words and patterns are most strongly associated with spam? What about ham?

### Deliverables for Part 3
- Your categories, with some specific examples and explanations
- Your answers to the questions about your models and features, and your thoughts on what makes spam difficult to detect

---

## Part 4: Adversarial Testing (10 points)

### Create Adversarial Examples (5 points)

Write at least **5 emails** of your own that should be classified as spam, but that try to avoid getting caught. Use techniques that real spammers use (e.g., swapping characters, as in "V1agra", or adding legitimate text). Test them on all of your classifiers. Which models hold up best?

Put your emails through the same preprocessing as the training data (e.g., lowercase, with a "Subject:" line) before you classify them. Try a few ordinary emails, too! Your classifiers learned what "ham" looks like from one company's email about 25 years ago, so they might be suspicious of yours.

### Robustness Analysis (5 points)

Next, take some emails from your test set and change them in each of these ways:

- **Typos and misspellings**: Swap random characters
- **Case variations**: Change the capitalization randomly
- **Synonym replacement**: Replace some of the words with synonyms
- **Content injection**: Add harmless text to spam emails

How much does each model's performance drop? Which one holds up best?

You might find that changing the case does nothing at all. The emails are already lowercase, and many models (e.g., `distilbert-base-uncased`, and anything that uses scikit-learn's default TF-IDF settings) convert their inputs to lowercase before they do anything else. If that's what happens with yours, just tell me why.

### Deliverables for Part 4
- The emails you wrote, and the results of both kinds of tests
- What those results say about your models' weaknesses

---

## Part 5: Real-World Considerations (5 points)

### Class Imbalance (2 points)

- How did you handle class imbalance in training? (The classes in this dataset are close to balanced, so your answer might be that you didn't need to.)
- What would happen if the mix of spam and ham changed once your classifier was in use?
- Should you use sampling techniques (e.g., SMOTE, which makes up new examples of the smaller class, or undersampling, which leaves out some examples of the larger one)?

### Deployment Scenarios (3 points)

Which model would you choose for each of these, and why? Use evidence from your own experiments.

- **Mobile email app**: Needs to be small and fast
- **Email server**: Can use larger models, but needs to handle lots of emails per second
- **Maximum accuracy**: No constraints, best possible performance

### Deliverables for Part 5
- Your answers about class imbalance, and a model for each scenario

---

## Submission Guidelines

### Getting Your Repository

I'll make a private repository for you for this assignment, and GitHub will email you an invitation. You'll need to accept the invitation before you can see your repository (or push anything to it). If you can't find the email, try checking your spam folder. Invitations run out after a week, so if yours stops working, please let me know and I'll send you another one.

Your repository will be called `ContextLab/spam-classifier-llm-course-YOUR_USERNAME`, and it starts out as a copy of [this template](https://github.com/ContextLab/spam-classifier-llm-course).

### Turning In Your Notebook

Your repository already has a notebook in it, called `Assignment2_SPAM_Classifier.ipynb`. That's the file you'll fill in and turn in. Please keep its name (and turn in just the one notebook), so that I know which file to grade!

**If you're working in Google Colab** (this is what I'd recommend):

1. Go to your repository on GitHub and click on `Assignment2_SPAM_Classifier.ipynb`. Then click the "Open in Colab" badge at the top.
2. Click **Copy to Drive** (at the top of the page). The badge opens the class template, which you can't save changes to, so do this *before* you start working.
3. Work on your copy. When you're ready to turn it in, choose **Runtime > Run all**, and make sure that everything runs without any errors.
4. Choose **File > Save a copy in GitHub**. Select your repository and the `main` branch, change the file path to `Assignment2_SPAM_Classifier.ipynb` (Colab adds "Copy_of_" to the beginning), and click **OK**.

The first time you do this, Colab will ask to connect to your GitHub account. If your repository isn't in the list, open Colab's settings (the gear icon), click **GitHub**, and check "Access private repositories and organizations".

**If you're working on your own computer**, clone your repository, work on the notebook there, and then push it:

```bash
git clone https://github.com/ContextLab/spam-classifier-llm-course-YOUR_USERNAME.git
cd spam-classifier-llm-course-YOUR_USERNAME
# ...work on Assignment2_SPAM_Classifier.ipynb, and save it with its outputs...
git add Assignment2_SPAM_Classifier.ipynb
git commit -m "Complete Assignment 2"
git push
```

If any of this is new to you, my [GitHub tutorial](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md) goes through each step.

**However you turned it in, please check that it worked.** Open your repository on [github.com](https://github.com) and click on your notebook. You should see your finished work there, including the outputs of your code. If you can't see it, then I can't either! You don't need to turn in anything on Canvas.

### Deadline

This assignment is due on **February 1, 2027 at 11:59 PM EST**. I'll grade the last version you pushed before the deadline. Problem sets lose 10 points (out of 100) for each week late, rounded up to the nearest whole week. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details. Once you get your grade back, you can also revise your work and [ask for a regrade](https://github.com/ContextLab/llm-course/blob/main/admin/github-tutorial.md#asking-for-a-regrade) (once per problem set).

### AI Disclaimer Statement

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so. If you worked with anybody else, please list their names here too.

### Notebook Requirements

Include all of your code (for training, evaluation, and analysis) and your explanations. You can organize your notebook however you'd like. Along with the five parts above, I'll be looking for:

- **An introduction and setup**: an overview of your approach (including the main decisions you made), loading the data, and some exploratory analysis
- **Data preprocessing**: your split, any text cleaning, and your feature engineering
- **A discussion**: What did you learn about spam classification? Which approach worked best, and why? What are the trade-offs between your models, and what are the limitations of your approach?
- **A reflection**: What was challenging? What surprised you? What would you do differently if you had more time or resources?
- **References**: any papers, datasets, code, or other resources that you used

Your notebook should run from top to bottom without errors in a clean Google Colab session, in under 60 minutes. (Using DistilBERT rather than BERT-base will help with this.) It should download any data and models that it needs, rather than assuming that the files are already there.

Set your random seeds (e.g., `np.random.seed(42)`), so that your results are reproducible. Training on a GPU can still give you slightly different numbers each time, so after your final "Run all", check that what you wrote still matches your results.

Split your code into functions with clear names (rather than one giant cell), and add comments wherever the logic isn't obvious. Use a header for each section, and explain what you're doing before each chunk of code.

I won't re-run your code for this assignment. Instead, I'll use the results and figures that are saved in your notebook, so **please make sure that your outputs are there when you turn it in**! Give your figures titles and labels, and save them as ordinary pictures (e.g., using matplotlib). Interactive figures (e.g., from plotly) won't show up when I look at your work.

### Before You Submit

- [ ] The notebook runs from top to bottom without errors in a fresh Colab session, and its random seeds are set
- [ ] All of your results and figures are saved in the notebook
- [ ] You've built three classifiers and an ensemble, and reported every metric for each of them
- [ ] The line of ranks for the unseen emails is there
- [ ] Your error analysis covers at least 20 mistakes (or all of them, if your models made fewer)
- [ ] You've run both kinds of adversarial tests
- [ ] You've explained what you did and why, and cited any outside resources that you used
- [ ] The "Live demo" section works
- [ ] The AI disclaimer is filled in, and it says who you worked with (if anyone)

---

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 4 (12:15–1:05)**. You'll have about 10 minutes:

1. **Run your classifier live** (about 3 minutes, 10 points). Show us what it says about a few emails, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can try their own emails.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your notebook open and already run before class starts.
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

You'll share the same notebook that you turn in, so you don't need to make a separate version. (My grading tools skip the "Live demo" section, so it won't affect your notebook's score.)

1. Open your copy of the notebook in Colab (the one in your Google Drive). Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
2. Test it the way your classmates will use it. Open the link in a private browser window, and sign in to Colab. Then run only the setup, one of your traditional classifiers, and the "Live demo" section. (Your transformer takes too long to train in class. Please pick a traditional classifier that trains quickly.) It should be ready to use in less than 2 minutes.
3. Post your link on Discord on the day of the session, before 12:15, and tell everybody which sections to run.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Grading Rubric (100 points)

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points.

Clear code, writing, and figures count as part of each section below (rather than being scored separately). The [syllabus](https://context-lab.com/llm-course/syllabus/) explains how the rest of the grading process works.

| Component | Points | Criteria |
|-|-|-|
| **Part 1: Traditional ML baseline** | 15 | Two classifiers, implemented properly (8); features you've documented and justified (4); tuning (3) |
| **Part 1: Neural/transformer model** | 15 | Implemented correctly (8); proper training, with the validation loss monitored (4); sequence length and preprocessing (3) |
| **Part 1: Ensemble** | 10 | Combines your models appropriately (5); compared on the same emails (5) |
| **Part 2: Quantitative metrics** | 15 | Computed correctly (5); a clear comparison table (5); confusion matrices and ROC curves (5) |
| **Part 2: Computational efficiency** | 5 | All four measurements (3); trade-offs (2) |
| **Part 2: Statistical significance** | 5 | Cross-validation (3); significance testing (2) |
| **Part 3: Error analysis** | 20 | Mistakes sorted into categories (8); patterns in the mistakes (6); comparison across models (3); feature importance (3) |
| **Part 4: Adversarial testing** | 10 | Your adversarial emails (5); robustness tests, with all four types of changes (3); your analysis of the weaknesses (2) |
| **Part 5: Real-world considerations** | 5 | Class imbalance (2); deployment recommendations, with reasons (3) |

Your score for Part 1 also depends on how your best classifier does on the [unseen emails](#classifying-the-unseen-emails).

**Bonus opportunities (+1 point each):**
- Exceptionally thorough analysis that goes beyond the requirements
- Novel techniques or insights that we haven't covered in class
- Additional robustness tests (e.g., multilingual spam, or new tricks that your classifiers have never seen)
- Deployment-ready code, with an API endpoint or containerization
- An interactive demo or visualization tool

For one of these to count, it has to work, and you need to explain it. Bonus points are capped at +5, so the maximum score is 105/100.

---

## Tips for Success

### Start Small

Get a simple model working first (e.g., Naive Bayes, before you try BERT). If one of your models isn't doing well, look at some specific emails that it got wrong. Are any of them mislabeled? Is your preprocessing doing something strange to URLs or special characters? Is your model predicting the same class for everything?

### Feature Engineering

TF-IDF has a lot of settings to play with (e.g., the range of n-grams, the maximum number of features, or the minimum and maximum document frequency). See what happens when you change them! If you're designing custom features, it helps to read some of the spam first, and to check that each feature actually varies in this dataset. (For example, counting words in ALL CAPS won't do anything, since there aren't any.)

### Overfitting

Choose your settings using a separate validation set (not your training or test sets). If your training accuracy is much higher than your validation accuracy, you're overfitting.

### Making Fair Comparisons

All of your models should use the same train/validation/test split, and you should report every metric (even the ones that don't look so good!). As you try things out, save each version of your model with a clear name, and jot down what you changed. I'm also interested in what *didn't* work, and why.

Try not to spend all of your time chasing the highest possible score. I'd much rather see that you understand what your classifiers are doing.

### Recommended Timeline

| Day | Tasks |
|-|-|
| 1 | Load and explore the data, remove the duplicates, and split it up |
| 2 | Build your two traditional classifiers |
| 3 | Fine-tune your neural model |
| 4 | Build your ensemble, compute your metrics, and make your tables and figures |
| 5 | Read through the mistakes, and look at which features matter |
| 6 | Run your adversarial tests, and write about the real-world considerations |
| 7 | Finish your write-up, check that your notebook runs cleanly, and turn it in |

---

## Using AI

You're encouraged to use Claude, ChatGPT, Gemini, or any other AI tool (including models that run on your own computer) ([here's how to set one up](https://context-lab.com/llm-course/coding-agents/)) to:
- Write code for loading the data, training the models, and making figures
- Debug errors

You must:
- Do the thinking yourself: decide which models and features to try, read through the misclassified emails, and work out what your results mean. If AI does those parts for you, you won't get much out of this assignment.
- Write your own explanations, analyses, and reflections, in your own words and without using AI
- Understand every line of code you submit. I might ask you to explain your choices in office hours, or while I'm grading.
- Tell me what AI did, in your [AI disclaimer](#ai-disclaimer-statement)

You're also welcome to talk about ideas with your classmates, but your submission needs to be your own work. Don't copy code from other students or from online sources without saying where it came from, and cite any papers, datasets, and significant code snippets that you use.

The [syllabus](https://context-lab.com/llm-course/syllabus/) has the full AI policy, including what happens if somebody doesn't follow it.

---

## Resources

### Key Libraries
- [Transformers](https://huggingface.co/docs/transformers) (BERT, DistilBERT, and RoBERTa), and its guide to [fine-tuning a text classifier](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- scikit-learn (traditional models, preprocessing, and metrics, including [confusion matrices](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix))
- [TextAttack](https://github.com/QData/TextAttack) (adversarial attacks on text models)
- pandas (working with data) and matplotlib/seaborn (figures)
- nltk/spaCy (preprocessing text)
- imbalanced-learn (handling class imbalance)

### Papers
- Sahami et al. (1998). [A Bayesian Approach to Filtering Junk E-Mail](https://cdn.aaai.org/Workshops/1998/WS-98-05/WS98-05-009.pdf)
- [Machine Learning for E-mail Spam Filtering: Review, Techniques and Trends](https://arxiv.org/abs/1606.01042) (a survey of the field)
- [DistilBERT](https://arxiv.org/abs/1910.01108) (a smaller, faster version of BERT)
- [TextFooler: Is BERT Really Robust?](https://arxiv.org/abs/1907.11932) (a way of generating adversarial text; AAAI 2020)
- [Learning from Imbalanced Data](https://doi.org/10.1109/TKDE.2008.239)
- [SMOTE: Synthetic Minority Over-sampling](https://arxiv.org/abs/1106.1813)

### Background Reading
- [A Plan for Spam](https://paulgraham.com/spam.html) (Paul Graham's essay on Bayesian spam filtering)
- [Precision and Recall](https://en.wikipedia.org/wiki/Precision_and_recall) (including the trade-off between them)
- [ROC Curves and AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc)

### Other Datasets (Optional)
- [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

---

## Questions?

Ask on our course Discord, come to office hours, or send me an email. It'll be easier to help if you've narrowed the problem down first (e.g., by testing one piece at a time), and if your question is specific.
