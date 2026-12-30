# Assignment 2: Advanced SPAM Classifier with Multi-Method Comparison

> **Getting your repository:** GitHub will email you an invitation to your own private repository ([details below](#getting-your-repository))
>
> **Due:** February 1, 2027 at 11:59 PM EST
>
> Do your work in the notebook that's already in your repository (I recommend using Google Colab), then save it back to your repository before the deadline.

---

## Overview

How does your email program know what's spam? In this assignment you'll build several spam classifiers, compare them, and then try to fool them. Getting a high score on this dataset turns out to be pretty easy, so most of what you'll learn will come from figuring out *why* your classifiers work, and what they still get wrong.

You will:
1. Implement several classifiers, using both traditional machine learning and neural networks
2. Compare how well they do, and how fast and large they are
3. Read through their mistakes, and look for patterns
4. Try to fool your own classifiers
5. Think through what it would take to use them on real email

I designed this to be about a week of work, and you'll have a bit longer than that to do it (January 21 to February 1). That assumes you're using AI tools to help you write your code, so that you can spend most of your time on the analysis.

## Learning Objectives

By the end of this assignment, you will be able to:
- Build a complete text classification pipeline, from designing features through choosing a model to deploy
- Compare traditional and neural approaches to the same task
- Evaluate classifiers using several different metrics
- Analyze a model's errors systematically, and use them to debug it
- Test a model the way an adversary would
- Choose between models by weighing their performance against their speed and size

## Dataset

The dataset ([`training.zip`](training.zip)) has two folders of plain text files, with one email per file:
- **spam/**: 12,956 spam emails
- **ham/**: 12,331 legitimate ("ham") emails

Much of the ham was sent or received by people at Enron (a large energy company) in the early 2000s, and the spam is from around the same time. Here are a few things to know before you start designing features:

- Somebody has already preprocessed the emails. The text is all lowercase (other than the word "Subject:" at the start of each email), and there are spaces around most of the punctuation marks.
- There aren't any headers other than the subject line, so you can't tell who sent an email or which servers it passed through. (Some of the emails do have forwarded messages in them, though.)
- 1,848 of the emails are exact copies of other emails in the dataset. Remove the duplicates *before* you split up your data. Otherwise some of your test emails will also be in your training data, and your scores will look better than they should.

You may split the data however you like (e.g., train/validation/test), but always test on emails that you didn't use for training. Consider using stratified splits, so that each set has about the same proportion of spam. You may also add emails from other spam datasets, as long as you cite your sources. If you do, check whether the classes are still balanced, and handle any imbalance appropriately.

## Required Components

### Part 1: Multiple Classifier Implementations (40 points)

You'll train three classifiers (two traditional and one neural), and then build an ensemble that combines them.

#### 1. Traditional ML Baseline (15 points)

Implement **two** of these:
- **Naive Bayes** with TF-IDF features
- **Support Vector Machine (SVM)** with TF-IDF features
- **Logistic Regression** with engineered features
- **Random Forest** with custom feature extraction

For each one, tell me what you chose and why:
- Your features (e.g., TF-IDF parameters, n-grams, custom features)
- Your preprocessing (e.g., stemming, or removing stop words)
- Your hyperparameters. Compare at least some of the possible settings, rather than only using the defaults.

Some features to consider:
- TF-IDF vectors (unigrams, bigrams, trigrams)
- Custom features, like the length of the email, or the number of URLs, exclamation marks, or dollar signs
- Phrases that show up in a lot of spam (e.g., "click here" or "free money")
- Character-level features, which can catch disguised words

#### 2. Neural/Transformer-Based Model (15 points)

Implement at least one of these:
- **Fine-tuned DistilBERT** (I'd recommend this one, since it's faster to train)
- **Fine-tuned BERT** (e.g., `bert-base-uncased`)
- **RoBERTa** or another transformer variant
- **Custom neural architecture** (LSTM/GRU with embeddings)

If you're using a pre-trained model, you'll need to fine-tune it on this dataset (using it "off the shelf" isn't enough). In your notebook:
- Report your learning rate, number of epochs, and batch size
- Decide what to do about long emails (i.e., how to truncate or pad them), and explain your choice
- Check for overfitting by keeping track of both the training and validation loss. Curves are nice for this, but a table of numbers is fine too.

#### 3. Ensemble Method (10 points)

Combine the predictions of your three classifiers. For example, you could use:
- **Voting** (a majority vote or weighted average)
- **Stacking** (training another classifier on the outputs of your models)
- **Boosting** (if you're using multiple traditional classifiers)

Describe your strategy. Then run the ensemble and each of the individual models on the same emails, and compare how they do. If the ensemble doesn't come out on top, that's OK! Your individual models will probably be so good that there isn't much left to improve.

### Part 2: Comprehensive Evaluation (25 points)

Report all of the following for each classifier (including the ensemble).

#### Quantitative Metrics (15 points)

- **Accuracy**: How many emails did it classify correctly?
- **Precision**: Of the emails it called spam, how many really are?
- **Recall**: Of the actual spam, how much did it catch?
- **F1 Score**: The harmonic mean of precision and recall
- **AUC-ROC**: The area under the receiver operating characteristic curve
- **Confusion Matrix**: A figure showing the true positives, false positives, true negatives, and false negatives

Put all of the metrics for all of your classifiers into **one comparison table**. Also include a figure with their ROC curves.

#### Computational Efficiency (5 points)

- **Training time**: How long did it take to train on your full training set?
- **Inference time**: On average, how long does it take to classify one email?
- **Model size**: How much memory does the saved model take up?
- **Throughput**: How many emails can it classify per second?

What are you trading off when you choose one model over another?

#### Statistical Significance (5 points)

- Use **cross-validation** (at least 5-fold) to see how much each model's performance varies. Report the means, standard deviations, and confidence intervals across folds.
- Use **statistical tests** to find out whether one model reliably does better than another

Cross-validating a neural model means training it five times, which can take a while. If you'd rather cross-validate only your traditional models, that's OK too, as long as you explain why.

### Part 3: Error Analysis (20 points)

#### Systematic Error Categorization (10 points)

1. **Find some mistakes**: Read through at least 20 misclassified emails (10 false positives and 10 false negatives). If your models made fewer mistakes than that, just look at all of them. Show me the relevant part of each email, rather than printing the whole thing (some of them are very long!).
2. **Categorize them**: Sort the mistakes into patterns. For example:
   - False positives (ham that was classified as spam) might include promotional emails or newsletters
   - False negatives (spam that slipped through) might include sophisticated phishing
3. **Look for what they have in common**, e.g.:
   - Words that show up in both spam and ham
   - Short emails with little context
   - Unusual formatting
   - Text that isn't in English

#### Comparative Error Analysis (5 points)

- Do different models make different mistakes?
- Are neural models better than traditional ones at catching certain types of spam?
- Where does the ensemble help the most (if it helps)?

#### Feature Importance Analysis (5 points)

- For your traditional models, which features matter most? (Use the feature coefficients, or [SHAP](https://shap.readthedocs.io/) values, which estimate how much each feature contributed to a prediction.)
- For your neural model, use attention visualization (which words does the model focus on?) or probing classifiers (small classifiers that you train on the model's internal representations, to see what information is in there)
- Which words and patterns are most strongly associated with spam? What about ham?

### Part 4: Adversarial Testing (10 points)

#### Create Adversarial Examples (5 points)

Write at least **5 emails** of your own that should be classified as spam, but that try to avoid getting caught. Use techniques that real spammers use (e.g., swapping characters, as in "V1agra", or adding legitimate text). Test them on all of your classifiers. Which models hold up best?

#### Robustness Analysis (5 points)

Next, take some emails from your test set and change them in each of these ways:
- **Typos and misspellings**: Swap random characters
- **Case variations**: Change the capitalization randomly
- **Synonym replacement**: Replace some of the words with synonyms
- **Content injection**: Add harmless text to spam emails

How much does each model's performance drop? Which one holds up best?

You might find that changing the case does nothing at all. The emails are already lowercase, and many models (e.g., `distilbert-base-uncased`, and anything that uses scikit-learn's default TF-IDF settings) convert their inputs to lowercase before they do anything else. If that's what happens with yours, just tell me why.

### Part 5: Real-World Considerations (5 points)

#### Class Imbalance (2 points)

- How did you handle class imbalance in training? (The classes in this dataset are close to balanced, so your answer might be that you didn't need to.)
- What would happen if the mix of spam and ham changed once your classifier was in use?
- Should you use sampling techniques (e.g., SMOTE, which makes up new examples of the smaller class, or undersampling, which leaves out some examples of the larger one)?

#### Deployment Scenarios (3 points)

Which model would you choose for each of these, and why? Use evidence from your own experiments.
- **Mobile email app**: Needs to be small and fast
- **Email server**: Can use larger models, but needs to handle lots of emails per second
- **Maximum accuracy**: No constraints, best possible performance

## Deliverables

You'll turn in one notebook, which should include all of your code (for training, evaluation, and analysis) and your explanations. You can organize your notebook however you'd like, but here's what I'll be looking for:

1. **Introduction and setup**: An overview of your approach (including the main decisions you made), loading the data, and some exploratory analysis
2. **Data preprocessing**: Your train/validation/test split, any text cleaning, and your feature engineering
3. **Models**: For each classifier, describe its architecture and features, how you chose its hyperparameters, and how you trained it
4. **Evaluation**: Your comparison table, figures (confusion matrices, ROC curves, training curves), and statistical tests
5. **Error analysis**: Your categories, some specific examples with explanations, which features matter, and what makes spam difficult to detect
6. **Adversarial testing**: The emails you wrote, your robustness tests, and what they say about your models' weaknesses
7. **Discussion**: What did you learn about spam classification? Which approach worked best, and why? What are the trade-offs between your models? Which would you recommend for each scenario? What are the limitations of your approach?
8. **Reflection**: What was challenging? What surprised you? What would you do differently if you had more time or resources?
9. **References**: Any papers, datasets, code, or other resources that you used
10. **AI disclaimer**: What you did versus what AI did, and who you worked with

### Notebook Requirements

- It should run from top to bottom without errors in a clean Google Colab session, in under 60 minutes. (Using DistilBERT rather than BERT-base will help with this.)
- It should download any data and models that it needs, rather than assuming that the files are already there
- Set your random seeds (e.g., `np.random.seed(42)`), so that your results are reproducible. Training on a GPU can still give you slightly different numbers each time, so after your final "Run all", check that what you wrote still matches your results.
- Split your code into functions with clear names (rather than one giant cell), and add comments wherever the logic isn't obvious
- Use a header for each section, and explain what you're doing before each chunk of code
- Give your figures titles and labels, and save them as ordinary pictures (e.g., using matplotlib). Interactive figures (e.g., from plotly) won't show up when I look at your work.

## Presenting Your Work (50 points)

You'll present this assignment during the X-hour on **Thursday, February 4 (12:15–1:05)**. You'll have about 10 minutes:

1. **Run your classifier live** (about 3 minutes, 10 points). Show us what it says about a few emails, using the "Live demo" section of your notebook. Please also share a link, so that the whole class can try their own emails.
2. **Walk us through part of your code** (about 5 minutes, 25 points). I'll choose the part at random, and you'll find out what it is when it's your turn. Everyone will get a different part. You'll put your notebook on the screen, and tell us what the idea is, how *your* code carries it out, what you tested, and how we can see that it works. You can run your code and draw on the whiteboard, but you won't be able to use notes or AI. Have your full notebook open and already run before class starts (the copy that you share for the demo won't have everything in it).
3. **Answer questions** from me and your classmates (about 2 minutes, 15 points).

The best way to prepare is to make sure that you understand how *all* of your notebook works. Try explaining each part out loud, without looking at your code!

### Sharing Your Demo

Your repository is private, so your classmates can't open it. To make a link that they can use:

1. In Colab, choose **File > Save a copy in Drive**.
2. In the copy, delete everything except the setup, one of your traditional classifiers, and the "Live demo" section. (Your transformer takes too long to train in class. Please pick a traditional classifier that trains quickly.)
3. Uncomment the last line of the demo.
4. Click **Share**, change "Restricted" to "Anyone with the link", and copy the link.
5. Open the link in a private browser window to make sure that it opens. Then run the whole copy in a fresh session. It should be ready to use in less than 2 minutes.
6. Post your link on Discord on the day of the session, before 12:15.

If your notebook is late, or if you can't make it to the session, you'll present to me during an office hour within 1 week of the X-hour. The [syllabus](https://context-lab.com/llm-course/syllabus/) has the details.

---

## Grading Rubric (100 points total)

If you meet all of the requirements, you'll earn a solid "B." To move into (potential) "A" territory, you'll need to go above and beyond, or go especially deep into one or more parts of the assignment. If you're not sure what that might look like, please ask me!

Your notebook is scored out of 100 points, using the categories below. That score counts for 50 of the 100 points for this assignment, and your presentation is worth the other 50. For example, if you earn 90 points for your notebook and 43 for your presentation, your grade would be 0.5 × 90 + 43 = 88. Bonus points only count if you earn at least 20 of the 25 walkthrough points.

Clear code, writing, and figures count as part of each section below (rather than being scored separately). The [syllabus](https://context-lab.com/llm-course/syllabus/) explains how the rest of the grading process works.

### Technical Implementation (40 points)
- **Traditional ML Models (15 points)**
  - Two different traditional classifiers, implemented properly (8 pts)
  - Features that you've documented and justified (4 pts)
  - Appropriate hyperparameter tuning (3 pts)

- **Neural/Transformer Model (15 points)**
  - A fine-tuned transformer or neural model, implemented correctly (8 pts)
  - A proper training procedure, where you monitor the validation loss (4 pts)
  - Handling of sequence length and preprocessing (3 pts)

- **Ensemble Method (10 points)**
  - An ensemble that combines your models appropriately (5 pts)
  - A comparison with the individual models on the same emails (5 pts)

### Evaluation and Analysis (45 points)
- **Quantitative Metrics (15 points)**
  - All of the required metrics, computed correctly (5 pts)
  - A clear comparison table that covers all of your models (5 pts)
  - Proper visualizations (confusion matrices, ROC curves) (5 pts)

- **Computational Efficiency (5 points)**
  - Training time, inference time, throughput, and model size (3 pts)
  - A discussion of the trade-offs (2 pts)

- **Statistical Rigor (5 points)**
  - Cross-validation, performed correctly (3 pts)
  - Statistical significance testing (2 pts)

- **Error Analysis (20 points)**
  - At least 20 mistakes (or all of them, if your models made fewer), sorted into categories (8 pts)
  - Patterns that you found in the mistakes (6 pts)
  - A comparison of the mistakes that different models make (3 pts)
  - Feature importance analysis (3 pts)

### Adversarial Testing and Robustness (10 points)
- Your adversarial emails (5 pts)
- Robustness tests, using all four types of changes (3 pts)
- Your analysis of your models' weaknesses (2 pts)

### Real-World Considerations (5 points)
- Discussion of class imbalance (2 pts)
- Recommendations for each deployment scenario, with your reasons (3 pts)

### Bonus Points (+1 point each, up to +5)
- **Exceptionally thorough analysis** that goes beyond requirements
- **Novel techniques or insights** not covered in class
- **Additional robustness tests** (e.g., multilingual spam, or new tricks that your classifiers have never seen)
- **Deployment-ready code** with API endpoint or containerization
- **Interactive demo** or visualization tool

For one of these to count, it has to work, and you need to explain it. The maximum score is 105/100.

## Evaluation Metrics

I won't re-run your code for this assignment. Instead, I'll use the results and figures that are saved in your notebook, so please make sure that your outputs are there when you turn it in!

I'll look at the best AUC you got on your own test set. Here's roughly what the numbers mean:
- **Minimum acceptable**: AUC > 0.85
- **Good performance**: AUC > 0.92
- **Excellent performance**: AUC > 0.96

If your best AUC is below 0.85, none of the three pieces of Part 1 can earn a "B" (even if everything else is there). At some point I'd like to test your classifiers on emails that you haven't seen. That test isn't ready yet, so for now I'll go by your own test set.

### Checking Your Work on Other Emails (Optional)

If you'd like to see how well one of your classifiers does on emails from somewhere else, you can use the function below. You'll need a zip file with "spam" and "ham" folders in it (e.g., made from one of the [other datasets](#datasets-optional-augmentation)). Don't use `training.zip` for this, since your classifier was trained on some of those emails. Some of the same emails might show up in the other datasets too, so check for those and take them out first. You'll also need to write a function called `classify_email` that takes the text of one email, and returns the probability that it's spam. (It can return 1 for spam and 0 for ham instead, but then the AUC won't be comparable to the one in your table.)

```python
import zipfile
import tempfile
from pathlib import Path
from sklearn.metrics import roc_auc_score

def evaluate_on_zip(zip_path, classify_email_fn):
    """
    Compute a classifier's AUC on a zip archive with "spam" and "ham" folders.

    Parameters:
    zip_path (str): Path to the zip archive.
    classify_email_fn (function): Takes the text of one email, and returns the
        probability that it's spam (or 1 for spam and 0 for ham).

    Returns:
    float: The AUC (Area Under the Curve) of the classifier.
    """
    labels, scores = [], []
    with tempfile.TemporaryDirectory() as folder:
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(folder)

        # The spam and ham folders may sit inside another folder in the archive
        data_root = next(Path(folder).rglob("spam")).parent

        for name, label in [("spam", 1), ("ham", 0)]:
            for file_path in (data_root / name).iterdir():
                if file_path.is_file():
                    text = file_path.read_text(encoding='utf-8', errors='ignore')
                    scores.append(classify_email_fn(text))
                    labels.append(label)

    return roc_auc_score(labels, scores)

auc_score = evaluate_on_zip('other_emails.zip', classify_email)
print(f"AUC: {auc_score:.4f}")
```

## Tips for Success

### Suggested Schedule

Here's one way to break up the work:

- **Day 1**: Load and explore the data, remove the duplicates, and split it up
- **Day 2**: Build your two traditional classifiers
- **Day 3**: Fine-tune your neural model
- **Day 4**: Build your ensemble, compute your metrics, and make your tables and figures
- **Day 5**: Read through the mistakes, and look at which features matter
- **Day 6**: Run your adversarial tests, and write about the real-world considerations
- **Day 7**: Finish your write-up, check that your notebook runs cleanly, and turn it in

### Using AI

You can (and should!) use AI to help you write code for this assignment. Loading the data, training the models, and making figures all take a fair amount of code, and AI can usually write it (and help you debug it) much faster than you or I could.

What I'm asking you to do yourself is the thinking: decide which models and features to try, read through the misclassified emails, and work out what your results mean. The written explanations of your methods and findings should be yours, too. If AI does those parts for you, then you won't get much out of this assignment.

### Feature Engineering

TF-IDF has a lot of settings to play with (e.g., the range of n-grams, the maximum number of features, or the minimum and maximum document frequency). See what happens when you change them! If you're designing custom features, it helps to read some of the spam first, and to check that each feature actually varies in this dataset. (For example, counting words in ALL CAPS won't do anything, since there aren't any.)

### Overfitting

Use a validation set that's separate from your training data, and choose your settings using the validation set (not the test set). If your training accuracy is much higher than your validation accuracy, you're overfitting.

### Debugging Poor Performance

If one of your models isn't doing well, get a simple model working first (e.g., Naive Bayes, before you try BERT), and then look at some specific emails that it got wrong. Are any of them mislabeled? Is your preprocessing doing something strange to URLs or special characters? Is your model predicting the same class for everything?

### Making Fair Comparisons

All of your models should use the same train/validation/test split, and you should report every metric (even the ones that don't look so good!). As you try things out, save each version of your model with a name that you'll recognize later, and jot down what you changed. I'm also interested in what *didn't* work, and why you think it didn't.

## Resources

### Spam Detection Research
- [A Plan for Spam](https://paulgraham.com/spam.html) - Paul Graham's essay on Bayesian spam filtering
- [A Bayesian Approach to Filtering Junk E-Mail](https://cdn.aaai.org/Workshops/1998/WS-98-05/WS98-05-009.pdf) - Sahami et al. (AAAI 1998)
- [Machine Learning for E-mail Spam Filtering: Review, Techniques and Trends](https://arxiv.org/abs/1606.01042) - A survey of the field

### Transformer Fine-Tuning
- [Hugging Face Transformers Documentation](https://huggingface.co/docs/transformers) - You'll need this for BERT/DistilBERT
- [Fine-tuning BERT for Text Classification](https://huggingface.co/docs/transformers/tasks/sequence_classification)
- [DistilBERT Paper](https://arxiv.org/abs/1910.01108) - Lighter, faster BERT variant

### Evaluation and Metrics
- [Precision and Recall](https://en.wikipedia.org/wiki/Precision_and_recall) - Understanding the trade-off
- [ROC Curves and AUC](https://developers.google.com/machine-learning/crash-course/classification/roc-and-auc)
- [Confusion Matrix Guide](https://scikit-learn.org/stable/modules/model_evaluation.html#confusion-matrix)

### Adversarial Robustness
- [TextFooler: Is BERT Really Robust?](https://arxiv.org/abs/1907.11932) - A way of generating adversarial text (AAAI 2020)
- [TextAttack: Framework for Adversarial Attacks](https://github.com/QData/TextAttack)

### Handling Imbalanced Data
- [Learning from Imbalanced Data](https://doi.org/10.1109/TKDE.2008.239)
- [SMOTE: Synthetic Minority Over-sampling](https://arxiv.org/abs/1106.1813)

### Python Libraries
- **scikit-learn**: Traditional ML, metrics, preprocessing
- **transformers**: BERT, DistilBERT, RoBERTa
- **pandas**: Data manipulation
- **matplotlib/seaborn**: Visualization
- **nltk/spaCy**: NLP preprocessing
- **imbalanced-learn**: Handling class imbalance

### Datasets (Optional Augmentation)
- [SpamAssassin Public Corpus](https://spamassassin.apache.org/old/publiccorpus/)
- [Enron Email Dataset](https://www.cs.cmu.edu/~enron/)
- [SMS Spam Collection](https://www.kaggle.com/datasets/uciml/sms-spam-collection-dataset)

If you use any of these, please cite them in your notebook.

## Submission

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

Please fill in the "AI disclaimer" section at the end of your notebook. In a few sentences, tell me what you did versus what AI did. For example: *"I designed the experiments and wrote the discussion. Claude wrote the plotting code, which I tested and edited. I have reviewed everything in this submission."* If you didn't use AI, just say so.

### Before You Submit

Please check that your notebook:

- Runs from top to bottom without errors in a fresh Colab session, and has its random seeds set
- Has three classifiers and an ensemble, with every metric reported for each of them
- Has the error analysis (with at least 20 mistakes, or all of them if your models made fewer) and both kinds of adversarial tests
- Shows all of your results and figures
- Explains what you did and why, and cites any outside resources that you used
- Has a "Live demo" section that works
- Has a filled-in "AI disclaimer" section that also says who you worked with (if anyone)

## Academic Integrity

You're welcome to talk about ideas with your classmates and to use AI (see [above](#using-ai)), but your submission needs to be your own work. In particular:
- Understand every line of code you submit. I might ask you to explain your choices in office hours, or while I'm grading.
- Don't copy code from other students or from online sources without saying where it came from
- Cite any papers, datasets, and significant code snippets that you use

## Getting Help

If you get stuck, please ask me in office hours or post on Discord! It'll be easier to help if you've narrowed the problem down first (e.g., by testing one piece at a time), and if your question is specific. And try not to spend all of your time chasing the highest possible score. I'd much rather see that you understand what your classifiers are doing.
