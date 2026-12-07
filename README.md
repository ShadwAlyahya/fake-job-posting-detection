# Fake Job Posting Detection Using Machine Learning

**Course:** CS432 – Artificial Intelligence  
**Instructor:** Arwa Khalid Alqusaibi

## Team Members
| Name | Student ID |
| :--- | :--- |
| Shadw Fahad Alyahya | `431201410` |
| Joud Alhoshani | `431201376` |
| Razan Alrasheed | `431217653` |
| Reema Alresheedi | `431201382` |
| Amsha Al-rashidi | `431201367` |

## Project Overview
Fake job advertisements are a real problem for people looking for work. Scammers post attractive offers to collect personal information (ID numbers, bank details, CVs) or to charge "registration fees". Job boards cannot check every posting by hand, so in this project we train a machine learning model that reads a job advertisement and predicts whether it is legitimate (`0`) or fraudulent (`1`).

We used the public EMSCAD Fake Job Postings dataset from Kaggle and compared three algorithms. The two best ones, Logistic Regression and Linear SVM, were tuned and evaluated on a held-out test set.

Everything (exploration, cleaning, modelling, evaluation) is in one notebook: `Fake_Job_Detection.ipynb`.

## 2. Dataset
- **Source:** Kaggle – Real / Fake Job Posting Prediction (EMSCAD) (`shivamb/real-or-fake-fake-jobposting-prediction`)
- **Kaggle Link:** https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction
- **Size:** `17,880` postings, `18` columns (`17,599` after removing duplicates)
- **Target:** `fraudulent` (`0` = legitimate, `1` = fraudulent)
- **Problem type:** binary classification

| Type | Columns |
| :--- | :--- |
| **Identifier (not used)** | `job_id` |
| **Text** | `title`, `company_profile`, `description`, `requirements`, `benefits` |
| **Categorical** | `location`, `department`, `salary_range`, `employment_type`, `required_experience`, `required_education`, `industry`, `function` |
| **Binary** | `telecommuting`, `has_company_logo`, `has_questions` |
| **Target** | `fraudulent` |

The data are public job advertisements. They contain no information about applicants, and e-mail addresses, URLs and phone numbers are already replaced by placeholders such as `#EMAIL_…#`, so no private data is used.

The raw CSV is not included in this repository. Download it from the Kaggle link above.

## 3. Exploratory Data Analysis

### Class Imbalance
Only `866` of the `17,880` postings (`4.8%`) are fraudulent, a ratio of about `1 : 19.6`. This affects how we work in three ways: we split the data with stratification, we use class weights in the models, and we do not rely on accuracy (a model that always says "legitimate" would already get about `95%`). We report precision, recall, F1 and PR-AUC for the fraud class instead.

### Missing Values
Many columns have a lot of missing values, for example `salary_range` (`84%`), `department` (`65%`) and `required_education` (`45%`). Before deciding what to do with them, we checked whether a missing value is related to fraud:

| Column | Fraud rate if missing | Fraud rate if present | Ratio |
| :--- | :---: | :---: | :---: |
| `company_profile` | `0.177` | `0.019` | `9.27` |
| `employment_type` | `0.069` | `0.043` | `1.60` |
| `required_education` | `0.056` | `0.042` | `1.31` |
| `industry` | `0.056` | `0.046` | `1.23` |
| `requirements` | `0.057` | `0.047` | `1.22` |
| `benefits` | `0.050` | `0.047` | `1.07` |
| `department` | `0.046` | `0.053` | `0.87` |
| `salary_range` | `0.043` | `0.078` | `0.55` |

Postings without a company profile are about nine times more likely to be fraudulent, which makes sense because a real employer normally describes itself. For `department` and `salary_range` the missing group is actually not riskier. So missingness is informative for some columns and not for others, and deleting rows or filling values blindly would throw that information away.

### Metadata and Fraud Rate
The dashed line is the overall fraud rate (about `4.8%`).
- Postings without a company logo have a fraud rate of about `16%`, compared to about `2%` with a logo.
- Postings without screening questions (about `6.8%`) are riskier than those with them (about `2.8%`).
- Telecommuting postings have a higher fraud rate (about `8.3%`) than on-site ones (about `4.7%`).
- The rate also changes with employment type (part-time is highest), required experience, and country (`US` is above average, Canada, India and the UK are well below).

### Text Length
Fraudulent postings tend to be shorter: the median length is about `1,656` characters, against about `2,560` for legitimate ones.

## 4. Data Cleaning and Missing-Value Handling
- **Duplicates:** We found `281` duplicated postings (ignoring `job_id`) and removed them before splitting the data, so that the same advertisement cannot appear in both the training and the test set. None of the duplicate groups had conflicting labels. After this step the fraud rate is `4.86%`.
- **Missing values:** We did not drop any rows, because that would remove a large part of the data and many of the few fraud examples. Each type of column is handled differently:

| Column(s) | What we did | Why |
| :--- | :--- | :--- |
| Text columns | Fill with an empty string and add a binary flag (`no_company_profile`, `no_requirements`, `no_benefits`, `no_description`) | Missing text is informative, and an empty string adds no words to TF-IDF |
| `department` | Add `no_department` flag; add the text to the main text field when present | Too sparse and has too many different values for one-hot encoding |
| `salary_range` | Add `has_salary` flag; extract `salary_min` and `salary_max` (log) when the range is numeric; fill the remaining gaps with the median inside the pipeline | Gets some numeric information out of the column |
| `location` | Keep only the country; unknown becomes `missing` | State and city are too detailed |
| `employment_type`, `required_experience`, `required_education`, `industry`, `function` | Fill with a separate category `missing` | "Not provided" becomes its own value instead of a guess |
| `telecommuting`, `has_company_logo`, `has_questions` | Nothing needed | No missing values |
| `job_id` | Removed | Only an identifier |

- **Text cleaning:** The placeholders `#URL_…#`, `#EMAIL_…#` and `#PHONE_…#` are turned into the tokens `urltoken`, `emailtoken` and `phonetoken` (their presence matters, the random code inside does not). HTML tags and special characters are removed and the text is converted to lower case.
- **Extra features:** From the raw text we also compute the text length and word count, the ratio of capital letters, the number of exclamation marks, and the number of URL / e-mail / phone placeholders. After this step we have `26` columns (`19` numeric, `6` categorical, `1` text).

## 5. Preprocessing and Train/Test Split
The data is split `80/20` with stratification (`random seed 42`):

| Set | Rows | Fraudulent | Fraud % |
| :--- | :---: | :---: | :---: |
| Train | `14,079` | `685` | `4.87` |
| Test | `3,520` | `171` | `4.86` |

The test set is only used once, at the end. Everything that learns from data (the TF-IDF vocabulary, the median for imputation, the category lists, the scaling) is wrapped in a scikit-learn `Pipeline`, so it is fitted on the training folds only. This avoids data leakage.

| Part | Transformation |
| :--- | :--- |
| Text | TF-IDF with unigrams and bigrams, English stop-words removed, `min_df=3`, `max_df=0.9`, sub-linear TF, up to `30,000` features |
| Categorical | One-hot encoding (values seen fewer than `5` times are grouped, unseen values ignored) |
| Numeric | Median imputation, then standardisation |

## 6. Algorithms
We compared three algorithms from different families and kept the best two. All of them use balanced class weights, so mistakes on the fraud class count more.

| Algorithm | Why we considered it |
| :--- | :--- |
| Logistic Regression | Standard baseline for TF-IDF text. It gives interpretable coefficients, so we can see which words push a posting towards "fraud". |
| Linear SVM | Often one of the best classifiers for high-dimensional sparse text, because it maximises the margin and works well when there are many more features than samples. |
| Random Forest | A non-linear tree ensemble, used to check whether non-linear patterns help compared to linear models. |

### Screening with 5-Fold Stratified Cross-Validation (Training Set Only)

| Model | Precision | Recall | F1 | PR-AUC | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | `0.785 ± 0.040` | `0.860 ± 0.027` | `0.820 ± 0.027` | `0.910 ± 0.023` | `0.988 ± 0.006` |
| Linear SVM | `0.825 ± 0.039` | `0.848 ± 0.026` | `0.836 ± 0.025` | `0.915 ± 0.020` | `0.988 ± 0.007` |
| Random Forest | `0.995 ± 0.009` | `0.582 ± 0.039` | `0.734 ± 0.031` | `0.898 ± 0.008` | `0.988 ± 0.002` |

Random Forest almost never raises a false alarm (precision `0.995`), but it misses about `40%` of the fraudulent postings (recall `0.58`). For this problem a missed scam is the worse mistake, so its F1 is clearly lower than that of the two linear models. Its PR-AUC is also slightly lower and it is much slower to train. A possible reason is that each tree only looks at a small random part of the `30,000` sparse TF-IDF features. ROC-AUC is about `0.99` for all three, so it does not help to separate them on such imbalanced data.

We therefore kept **Logistic Regression** and **Linear SVM** as our two final algorithms.

## 7. Training, Validation and Tuning
### Hyper-Parameter Tuning
We used grid search with the same `5` stratified folds and tuned the regularisation strength `C`, using PR-AUC as the score (it does not depend on a threshold and suits imbalanced data).

| Model | Values of `C` tried | Best `C` | CV PR-AUC |
| :--- | :--- | :---: | :---: |
| Logistic Regression | `1, 3, 10, 30, 100` | `30` | `0.9144` |
| Linear SVM | `0.05, 0.1, 0.3, 1, 3` | `3` | `0.9205` |

For the SVM the best value is at the edge of the grid we tried, so a larger `C` might help slightly, but the curve is already almost flat there.

### Decision Threshold
We also searched for the threshold that maximises F1 using out-of-fold (`cross_val_predict`) predictions on the training set only (optimising the decision threshold rather than calibrating probabilities). This gave `0.60` for Logistic Regression and `0.11` for the SVM.

## 8. Results on the Test Set
Final evaluation on the `3,520` test postings (`171` fraudulent). We report both the default threshold and the tuned one.

| Model | Threshold | Precision | Recall | F1 | MCC | Accuracy | PR-AUC | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | default | `0.8683` | `0.8480` | `0.8580` | `0.8509` | `0.9864` | `0.9417` | `0.9918` |
| Logistic Regression | tuned (`0.60`) | `0.9276` | `0.8246` | `0.8731` | `0.8686` | `0.9884` | `0.9417` | `0.9918` |
| Linear SVM | default | `0.9470` | `0.8363` | `0.8882` | `0.8847` | `0.9898` | `0.9416` | `0.9929` |
| Linear SVM | tuned (`0.11`) | `0.9444` | `0.7953` | `0.8635` | `0.8606` | `0.9878` | `0.9416` | `0.9929` |

The confusion matrices use the tuned thresholds: **Logistic Regression** (tuned) finds `141` of the `171` frauds and raises `11` false alarms (false positives); **Linear SVM** (tuned) finds `136` and raises `8` false alarms.

What we take from these results:
* Both models rank fraudulent postings far above legitimate ones (PR-AUC about `0.94`, ROC-AUC about `0.99`), and they are practically tied.
* Across all four configurations, **Linear SVM** with the default threshold achieves the highest F1 (`0.888`), while among the threshold-tuned variants **Logistic Regression** achieves the highest F1 (`0.873`).
* Changing the threshold gave Logistic Regression a better balance (precision up from `0.87` to `0.93`, recall down from `0.85` to `0.82`) but it made the SVM slightly worse (F1 from `0.888` to `0.864`). With only `685` fraud examples in the training set, the best threshold is noisy, so we do not claim that tuning it is a reliable improvement. In practice the threshold is a choice about how many scams a platform wants to catch versus how many false alarms it can review.
* Accuracy is about `99%` for all variants, but it is not very informative here because of the imbalance.

### Over-Fitting Check

| Model | Train PR-AUC | CV PR-AUC | Test PR-AUC |
| :--- | :---: | :---: | :---: |
| Logistic Regression | `1.000` | `0.9144` | `0.9417` |
| Linear SVM | `1.000` | `0.9205` | `0.9416` |

The training score is `1.0` because linear models with tens of thousands of features can fit the training data perfectly. The cross-validation and test scores are close to each other, so the tuning did not over-fit to the validation folds.

## 9. What the Model Learned, and Where It Fails
These are the coefficients of the Logistic Regression model:
* Many of the strongest fraud indicators make sense: asking applicants to go to an external link (`link urltoken`, `using link`, `apply using`), promises of easy income (`money`, `income`, `earn`), and generic entry-level titles (`receptionist`, `csr`, `administrative`).
* Legitimate postings are linked to business vocabulary (`client`, `commission`, `payroll`) and to some industries (`Internet`, `Education Management`, `Restaurants`).
* Some features are clearly specific to this dataset and not general fraud signals. For example `accion`, `timejob` and `accion story` probably come from one recurring posting campaign, and `country_GR` (Greece) is a strong "legitimate" signal only because of how the data was collected. This means the model has partly learned the quirks of this dataset, so it may not work as well on another job board.

**Error analysis (Logistic Regression, tuned threshold):** `30` fraudulent postings were missed and `11` legitimate ones were flagged (false positives). The missed ones are mostly generic, normal-looking jobs (for example `"Writers"`, `"HES Manager"`, `"Final Expense Agent"`) with no obvious red flags, and none of them has a company profile. The false alarms are also generic, high-volume roles (customer service, bookkeeper, sales representative), which are exactly the kind of jobs scammers imitate. These cases are hard even for a person, so a real system should send borderline postings to a human moderator instead of deleting them automatically.

## 10. Ethical Considerations and Social Implications
- **Data:** We only used public job advertisements. The dataset contains no personal data about applicants and contact details are anonymised, so no sensitive private data is used without consent. The dataset is cited below.
- **Positive impact:** A system like this can protect job seekers (especially fresh graduates and unemployed people) from identity theft and fee scams, reduce the manual work of moderators, and increase trust in online job platforms.
- **Risks:**
  - **False positives hurt real employers:** The model learned that missing information (no logo, no company profile) is suspicious, so small companies with short postings may be flagged unfairly. Flagged postings should be reviewed by a person, not removed automatically.
  - **Possible bias:** The model uses features such as country and industry. Fraud rates differ by country in the training data, so legitimate postings from some regions could be flagged more often. A fairness check by region and industry would be needed before real use.
  - **Scammers adapt:** Once they know what is detected, they change their wording (the postings we missed are already the more ordinary-looking ones), so the model would need regular re-training with new labelled data.
  - **Transparency:** Using an interpretable model lets a platform explain why a posting was flagged, which is important if an employer wants to appeal.
  - **Dataset limits:** The data is mostly English and comes from one job board and one period of time.

## 11. Limitations and Future Work
- All results are for this one dataset, and some of the learned features are specific to it.
- The test set has only `171` fraudulent postings, so the test metrics have a fairly wide uncertainty (a difference of a few postings changes recall by about `1–2` points).
- We did not try transformer models, which could understand the meaning of the text better than TF-IDF. This is the most natural next step, together with multilingual data, a fairness audit, and probability calibration.

## 12. Repository Structure
```text
fake-job-posting-detection/
├── Fake_Job_Detection.ipynb      # full notebook with outputs
├── README.md
├── requirements.txt
├── .gitignore
├── figures/                      # plots used in this README
└── artifacts/
    ├── test_results.csv          # test metrics table
    └── fake_job_models.joblib    # trained models and thresholds
```
## 13. How to Run
1. Clone the repository and install the libraries (we used a virtual environment):
git clone https://github.com/ShadwAlyahya/fake-job-posting-detection.git
cd fake-job-posting-detection
pip install -r requirements.txt
2. Download `fake_job_postings.csv` from Kaggle and put it in the same folder as the notebook.
3. Open `Fake_Job_Detection.ipynb` in Jupyter or VS Code and run all cells (**Run All**). You can also upload the notebook and the CSV to Google Colab and use **Runtime → Run all**.

The full run took about `22` minutes on our machine. Most of the time is spent on the model comparison and the grid search (the Random Forest is the slowest part). The random seed is `42` everywhere. Small differences in the numbers between runs or machines are possible (different scikit-learn versions can change some values slightly).

## 14. Using the Saved Models
`artifacts/fake_job_models.joblib` contains the two fitted pipelines and their thresholds:
import joblib

bundle = joblib.load("artifacts/fake_job_models.joblib")
model = bundle["models"]["Logistic Regression"]
threshold = bundle["thresholds"]["Logistic Regression"]
To score a new posting, it first has to be converted with the `build_features` function defined in the notebook (section 5.3), then `model.decision_function(features)` gives a score, and the posting is flagged as fraudulent if the score is above the threshold. The notebook has a ready example, `predict_posting()`, in its last section. The file should be loaded with the same scikit-learn version that was used to create it.

## 15. Project Requirements Checklist

| Requirement | Where |
| :--- | :--- |
| Working AI model on a real-world problem | Sections 1 and 8 |
| Clear problem statement | Section 1 |
| Public dataset, with source, features and pre-processing | Sections 2, 4 and 5 |
| Ethical use of data | Sections 2 and 10 |
| At least two algorithms, with reasons for the choice | Section 6 (Logistic Regression and Linear SVM, compared with Random Forest) |
| Training, testing and validation steps | Sections 5, 7 and 8 |
| Ethical considerations and social implications | Section 10 |
| Standard libraries (Python, scikit-learn) | Sections 12 and 13 |
| Bonus: Jupyter Notebook and GitHub | This repository |
| Citations for external resources | Section 16 |

## 16. References
- S. Bansal, *Real / Fake Job Posting Prediction*, Kaggle. https://www.kaggle.com/datasets/shivamb/real-or-fake-fake-jobposting-prediction (based on the EMSCAD dataset from the University of the Aegean).
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python", *Journal of Machine Learning Research* 12, 2011.
- Libraries: `pandas`, `NumPy`, `matplotlib`, `seaborn`.

No pre-trained models were used.
