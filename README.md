# 🇮🇳 Indian Gender Prediction from First Names

An ML pipeline that predicts gender from Indian first names using **Sanskrit grammar-based features** and **compound word decomposition**.

## 🎯 Results

| Model | Accuracy | F1 Score | CV Accuracy |
|-------|----------|----------|-------------|
| Naive Bayes | 87.7% | 87.7% | 87.2% |
| Logistic Regression | 89.2% | 89.2% | 86.6% |
| **Random Forest** 🏆 | **90.4%** | **90.4%** | **89.3%** |

Trained on **59,162 unique Indian names** from 4 sources.

## 💡 Key Insight: Sanskrit Grammar = Gender Rules

Most Indian names derive from Sanskrit, where **word endings determine grammatical gender**:

```
Sanskrit Rule            → Indian Name Pattern
───────────────────────────────────────────────
Feminine (-ā / -ī)       → Sunita, Kavita, Shruti
Masculine (consonant)    → Rajesh, Vikram, Suryansh
-esh (lord/god)          → Ramesh, Suresh, Ganesh
-ita (past participle)   → Sunita, Anita (feminine)
-ika (diminutive fem.)   → Deepika, Radhika
```

The `sanskrit_gender_score` feature is the **#1 most important feature** in the model.

### Compound Word Decomposition (Samāsa)

The model also handles compound names where the terminal word determines gender:

```
Chintamani = chinta + mani (jewel, MASC)  → ♂ Male
Lakshmibai = lakshmi + bai (lady, FEM)    → ♀ Female
Jawaharlal = jawahar + lal (darling, MASC) → ♂ Male
```

## 🚀 Quick Start

### Setup
```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy scikit-learn matplotlib seaborn
```

### Train the Model
```bash
# v1: Basic model with curated dataset
python3 gender_model.py

# v2: Enhanced with Sanskrit features + large dataset
python3 gender_model_v2.py
```

### Predict a Name
```python
from gender_model_v2 import load_model, predict_gender

model, le = load_model()
gender, confidence = predict_gender("Suryansh", model, le)
print(f"{gender} ({confidence:.1f}%)")  # M (99.2%)
```

## 📁 Project Structure

```
├── gender_model.py          # v1: Basic ML pipeline
├── gender_model_v2.py       # v2: Sanskrit + compound word analysis
├── data/
│   ├── indian_names.csv           # Curated 3.2K names
│   ├── kaggle_gender_data.csv     # Kaggle 54K names
│   ├── github_female_names.csv    # GitHub 15K female names
│   ├── github_male_names.csv      # GitHub 15K male names
│   └── indian_names_large.csv     # Merged 59K dataset
├── models/
│   ├── gender_model.pkl           # v1 trained model
│   └── gender_model_v2.pkl        # v2 trained model
└── outputs/
    ├── eda_overview.png
    ├── model_comparison_v2.png
    ├── confusion_matrix_v2.png
    ├── roc_curves_v2.png
    └── feature_importance_v2.png
```

## 📊 Features (205 total)

| Category | Count | Examples |
|----------|-------|---------|
| Suffix patterns | 78 | last1_a, last2_ni, last3_ita |
| Prefix patterns | 52 | first1_s, first2_ra |
| Vowel/consonant | 8 | vowel_ratio, consonant_count |
| Sanskrit grammar | 25 | sanskrit_gender_score, sans_fem_ika |
| Compound words | 5 | compound_masculine, compound_found |
| Language origin | 5 | origin_punjabi, origin_sanskrit_hindi |
| Other | 32 | length, syllable_count, aspirated_ending |

## 📈 Data Sources

1. **Curated** (3,216 names) — Hand-picked Hindi, South Indian, Bengali, Punjabi, Gujarati, Marathi, and Muslim names
2. **Kaggle** (53,982 names) — [Indian Names by Gender](https://www.kaggle.com/datasets/ananysharma/indian-names-dataset)
3. **GitHub** (29,241 names) — [Dataset-indian-names](https://github.com/balasahebgulave/Dataset-indian-names)
4. **Compound** (112 names) — Sanskrit compound word names (samāsa)

## 📄 License

MIT
