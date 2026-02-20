#!/usr/bin/env python3
"""
Gender Prediction Model v2 — with Linguistic Origin Analysis
=============================================================
Enhancement: Adds Sanskrit/Hindi grammar-based gender rules and
language origin detection features to improve prediction accuracy.

Key Insight: Most Indian names derive from Sanskrit, where gender
patterns are highly systematic:
  - Feminine: ends in -ā (transliterated as -a/-aa), -ī (-i/-ee), -ū (-u)
  - Masculine: ends in consonant, -a (short), -an, -esh, -endra
  - Neuter: ends in -am/-um (rarely used in names)

Run: python3 gender_model_v2.py
"""

import os
import random
import string
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score
)
from sklearn.preprocessing import LabelEncoder
import pickle

# ============================================================
# CONFIG
# ============================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)
random.seed(RANDOM_STATE)


# ============================================================
# SANSKRIT / HINDI LINGUISTIC RULES
# ============================================================
"""
अ (a)   → Masculine: Ram, Mohan, Krishna (short 'a')
आ (aa)  → Feminine: Sita, Radha, Puja (long vowel, transliterated as -a too)
इ (i)   → Feminine: Shruti, Rukmini, Gayatri
ई (ee)  → Feminine: Lakshmi, Laxmi, Janaki
उ (u)   → Masculine: Vishnu, Shambhu, Banu
ऊ (oo)  → Can be either
ए (e)   → Rare in endings
ओ (o)   → Rare in endings

Key patterns in transliterated Hindi/Sanskrit names:
- Feminine suffixes: -a (long, like Sunita), -i, -ini, -ita, -ika,
                     -ila, -isha, -ati, -anti, -alli, -uma, -ama
- Masculine suffixes: -sh, -n, -m, -r, -t, -k, -j, -v, -d, -l,
                      -esh, -an, -am, -av, -aj, -endra, -anth,
                      -deep, -dev, -pal, -raj, -bir, -jit, -vir
"""

# Sanskrit-based feminine suffix patterns (ranked by specificity)
SANSKRIT_FEMININE_SUFFIXES = [
    # 3+ char suffixes (most specific)
    "itha", "itha", "ishi", "ashi",
    "rika", "nika", "mika", "tika", "lika", "vika", "dika",
    "nita", "mita", "rita", "lita", "vita", "gita", "jita", "kita",
    "mini", "vani", "rani", "hani", "dani", "lani", "bani",
    "ushi", "ashi", "oshi", "ishi",
    "athi", "ithi", "uthi",
    "adha", "idha", "udha",
    "alla", "ella", "illa",
    "amma", "umma",
    "isha", "usha", "osha",
    "anti", "enti", "inti",
    "ashi",
    "eena", "oona", "aana",
    "avni", "ahna", "arna",
    "aya", "oya", "uya",
    "atri", "utri",
    "eya",
    # 2 char suffixes
    "ka", "ta", "na", "la", "ra", "ma", "da", "pa", "sa", "ba", "ga", "ja",
    "ki", "ti", "ni", "li", "ri", "mi", "di", "pi", "si",
    "hi", "vi", "gi",
    "ya", "wa",
    "ee", "aa",
]

# Sanskrit-based masculine suffix patterns (ranked by specificity)
SANSKRIT_MASCULINE_SUFFIXES = [
    # 4+ char patterns (most specific)
    "endra", "indra", "anand",
    "deep", "preet", "meet",
    "nath", "math",
    # 3 char suffixes
    "esh", "ash", "ish", "ush", "osh",
    "ant", "ent", "int",
    "raj", "tej",
    "dev", "dav",
    "pal", "bal",
    "bir", "vir",
    "jit", "git", "mit",
    "man", "van", "han", "pan", "ran", "dan", "ban", "jan",
    "nav", "lav", "tav",
    "kar", "har", "par",
    "ram", "lam", "yam",
    "ank", "ink",
    "ang", "ing",
    "nsh", "rsh",
    # 2 char patterns
    "sh", "th", "kh", "ph", "ch", "bh", "dh", "gh",
    "av", "ev", "iv",
    "aj", "ej", "ij",
    "ak", "ek", "ik", "uk",
    "at", "et", "it", "ut",
    "an", "en", "in", "un",
    "ar", "er", "ir", "ur",
    "am", "em", "im", "um",
    "al", "el", "il", "ul",
]

# ============================================================
# SANSKRIT COMPOUND WORD (SAMĀSA) DECOMPOSITION
# ============================================================
# In Sanskrit, compound names follow the gender of the LAST
# meaningful word, not the surface suffix. For example:
#   Chintamani = chinta (worry) + mani (jewel, MASC) → Male
#   Padmini    = padma (lotus) + ini (fem. suffix)   → Female
#   Lakshmikant = lakshmi + kant (beloved, MASC)     → Male
#
# These are standalone nouns that can appear at the END of a
# compound name and override suffix-based gender detection.

# Masculine terminal words in compound names
COMPOUND_MASCULINE_WORDS = {
    # Nouns (masculine in Sanskrit)
    "mani": "jewel/gem",        # Chintamani, Suryamani, Ratnmani
    "mohan": "enchanter",       # Gopalmohan, Krishnamohan
    "kishore": "youth",         # Nandkishore, Balkishore
    "kant": "beloved",          # Lakshmikant, Radhakant
    "kanti": "radiance",        # Note: -kanti is masc (radiance personified)
    "nandan": "son/joy",        # Govindan, Nandan
    "sagar": "ocean",           # Dharamsagar, Pritsagar
    "ratan": "jewel",           # Nauratan, Chatratan
    "gopal": "cowherd",         # Krishnagopal
    "chand": "moon",            # Ramchand, Daulatchand
    "chandra": "moon",          # Ramchandra, Harichandra
    "shankar": "Shiva",         # Jaishankar, Ramshankar
    "prasad": "grace",          # Ramprasad, Deviprasad
    "dayal": "merciful",        # Ramdayal, Haridayal
    "swarup": "form",           # Shyamswarup, Ramswarup
    "murari": "Krishna",        # a name of Krishna
    "murli": "flute",           # Murlidhar
    "dhar": "bearer",           # Murlidhar, Gangadhar
    "nath": "lord",             # Jagannath, Vishwanath
    "pati": "lord/husband",     # Ganapati, Pashupati
    "shekhar": "crest",         # Chandrasekhar, Jatashekhar
    "bhushan": "ornament",      # Deshbhushan, Ratnabhushan
    "vardhan": "increaser",     # Harshavardhana
    "hari": "Vishnu",           # Shrihari, Madanhari
    "lal": "darling/red",       # Motilal, Jawaharlal, Bansilal
    "narayan": "Vishnu",        # Laxminarayan, Satyanarayan
    "kishan": "Krishna",        # Balkishan, Nandkishan
    "mohi": "enchanted",        # Not common standalone
    "vilas": "grace",           # Anandvilas
    "sundar": "beautiful",      # Ramsundar
}

# Feminine terminal words in compound names
COMPOUND_FEMININE_WORDS = {
    # Nouns (feminine in Sanskrit)
    "devi": "goddess",          # Mahadevi, Saraswatidevi
    "bai": "lady",              # Lakshmibai, Ahilyabai
    "kumari": "maiden",         # Rajkumari
    "rani": "queen",            # Rajrani, Lakshmirani
    "mala": "garland",          # Pushpmala, Ratnamala
    "lata": "creeper",          # Hemlata, Shyamlata
    "vati": "possessing",       # Saraswati, Bhagwati
    "wati": "possessing",       # Bhagwati variant
    "maya": "illusion",         # Mahamaya
    "ganga": "river",           # Rajganga
    "jyoti": "light",           # Deepjyoti, Amarjyoti (but can be unisex)
    "lakshmi": "goddess",       # Mahalakshmi, Rajalakshmi
    "laxmi": "goddess",         # variant
    "sundari": "beautiful one", # Trilokanasundari
    "prabha": "radiance",       # Chandraprabha
    "kala": "art",              # Shashikala, Chandrakala
    "rekha": "line",            # Surekha
}

# Gender-ambiguous terminal words (context-dependent)
COMPOUND_AMBIGUOUS_WORDS = {
    "priya": "beloved",         # Male: Ranvijaypriya; Female: Priya (standalone)
    "deep": "lamp",             # Both: Sandeep (M), Kuldeep (M), but root is masc
    "jyoti": "light",           # Both: Jyoti (F standalone), Amarjyoti (M)
    "kiran": "ray",             # Both: equally used
    "suman": "flower",          # Both: equally used
}


def decompose_compound(name):
    """
    Attempt to decompose a name into compound parts.
    Returns (word_found, gender, meaning) or (None, None, None)
    Checks LONGEST match first (greedy).
    """
    name_lower = name.lower().strip()

    # Check masculine compounds (longest match first)
    best_masc = None
    for word, meaning in COMPOUND_MASCULINE_WORDS.items():
        if name_lower.endswith(word) and len(name_lower) > len(word):
            if best_masc is None or len(word) > len(best_masc[0]):
                best_masc = (word, "M", meaning)

    # Check feminine compounds (longest match first)
    best_fem = None
    for word, meaning in COMPOUND_FEMININE_WORDS.items():
        if name_lower.endswith(word) and len(name_lower) > len(word):
            if best_fem is None or len(word) > len(best_fem[0]):
                best_fem = (word, "F", meaning)

    # Check ambiguous compounds
    best_amb = None
    for word, meaning in COMPOUND_AMBIGUOUS_WORDS.items():
        if name_lower.endswith(word) and len(name_lower) > len(word):
            if best_amb is None or len(word) > len(best_amb[0]):
                best_amb = (word, "A", meaning)

    # Pick the longest match overall
    candidates = [c for c in [best_masc, best_fem, best_amb] if c is not None]
    if not candidates:
        return None, None, None

    # Longest match wins
    best = max(candidates, key=lambda x: len(x[0]))
    return best


# Language origin markers
SOUTH_INDIAN_MARKERS = [
    "krishna", "kumar", "rajan", "nathan", "sundaram", "subra",
    "venkat", "ganesh", "lakshm", "anand", "murth", "swamy",
    "appa", "aiyan", "arasu", "selva", "thiru", "muthu",
    "balaji", "palani", "natara", "chandra", "rama",
]

PUNJABI_MARKERS = [
    "preet", "deep", "jit", "inder", "bir", "pal",
    "meet", "leen", "winder", "jeet", "gur", "har",
    "man", "simran", "nav", "jas", "suk", "rav",
    "amar", "bal", "dal", "kam", "lak",
]

BENGALI_MARKERS = [
    "jit", "joy", "deep", "brata", "jeet",
    "shree", "nath", "dev", "kumar", "subha",
    "parna", "neeta", "shri", "sou", "deb",
]

MUSLIM_NAME_MARKERS = [
    "mohammed", "md", "ahmad", "ali", "khan",
    "hussain", "hasan", "abdul", "sheikh",
    "fatima", "ayesha", "zahra", "khadija",
    "nasreen", "parveen", "shabnam", "gulnaz",
]


def detect_language_origin(name):
    """Detect the likely linguistic origin of the name."""
    name_lower = name.lower().strip()

    origins = {
        "south_indian": 0, "punjabi": 0, "bengali": 0,
        "muslim": 0, "sanskrit_hindi": 0
    }

    for marker in SOUTH_INDIAN_MARKERS:
        if marker in name_lower:
            origins["south_indian"] += 1

    for marker in PUNJABI_MARKERS:
        if marker in name_lower:
            origins["punjabi"] += 1

    for marker in BENGALI_MARKERS:
        if marker in name_lower:
            origins["bengali"] += 1

    for marker in MUSLIM_NAME_MARKERS:
        if marker in name_lower:
            origins["muslim"] += 1

    # If no strong regional signal, default to Sanskrit/Hindi
    if max(origins.values()) == 0:
        origins["sanskrit_hindi"] = 1

    return origins


def sanskrit_gender_score(name):
    """
    Compute a gender score based on Sanskrit grammar rules.
    Returns a value from -1.0 (strongly feminine) to +1.0 (strongly masculine).
    Now includes compound word decomposition (samāsa analysis).
    """
    name_lower = name.lower().strip()
    masculine_score = 0
    feminine_score = 0

    # ── COMPOUND WORD CHECK (highest priority) ──
    # If the name is a Sanskrit compound, the terminal word's
    # gender overrides suffix-based analysis.
    compound_word, compound_gender, compound_meaning = decompose_compound(name)
    if compound_word is not None:
        if compound_gender == "M":
            masculine_score += 4.0  # Strong override
        elif compound_gender == "F":
            feminine_score += 4.0   # Strong override
        # Ambiguous compounds don't add score — fall through to suffix analysis

    # ── SUFFIX-BASED ANALYSIS ──
    # Check masculine suffix matches (more specific = higher weight)
    for i, suffix in enumerate(SANSKRIT_MASCULINE_SUFFIXES):
        if name_lower.endswith(suffix):
            weight = 3.0 if len(suffix) >= 4 else (2.0 if len(suffix) >= 3 else 1.0)
            masculine_score += weight
            break  # Take most specific match only

    # Check feminine suffix matches
    for i, suffix in enumerate(SANSKRIT_FEMININE_SUFFIXES):
        if name_lower.endswith(suffix):
            weight = 3.0 if len(suffix) >= 4 else (2.0 if len(suffix) >= 3 else 1.0)
            feminine_score += weight
            break

    # Additional Sanskrit rules
    # Rule: Names ending with consonant cluster are almost always masculine
    if len(name_lower) >= 2 and name_lower[-1] not in "aeiou" and name_lower[-2] not in "aeiou":
        masculine_score += 1.5

    # Rule: Names ending in -i are often feminine in Sanskrit (Lakshmi, Gauri, etc.)
    # BUT skip this if we already found a masculine compound word
    if name_lower.endswith("i") and not name_lower.endswith(("ji", "vi")):
        if compound_gender != "M":  # Don't penalize if compound says male
            feminine_score += 0.5

    # Rule: Names ending in long -a (common transliteration) are often feminine
    if name_lower.endswith("a") and len(name_lower) > 4:
        if name_lower.endswith(("ita", "ika", "ina", "ima", "ila", "isha", "usha", "atha")):
            feminine_score += 1.5
        elif name_lower.endswith(("nda", "tra", "dra", "bha", "sha")):
            masculine_score += 0.5

    # Rule: Names with -endra, -esh, -nath are masculine honorifics
    for honorific in ["endra", "esh", "nath", "dev", "raj", "deep"]:
        if honorific in name_lower:
            masculine_score += 2.0
            break

    # Rule: Names with -devi, -lakshmi, -priya are feminine
    for fem_word in ["devi", "lakshmi", "priya", "kumari", "rani"]:
        if fem_word in name_lower:
            feminine_score += 2.0
            break

    total = masculine_score + feminine_score
    if total == 0:
        return 0.0

    # Normalize to [-1, 1]: negative = feminine, positive = masculine
    return (masculine_score - feminine_score) / total


# ============================================================
# DATASET (reuse from v1)
# ============================================================
def create_dataset():
    """Create large Indian names dataset from multiple sources."""
    print("\n" + "="*60)
    print("📦 STEP 1: Creating Indian Names Dataset (LARGE)")
    print("="*60)

    all_dfs = []

    # ── Source 1: Our curated dataset (v1) ──
    csv_path = os.path.join(DATA_DIR, "indian_names.csv")
    if os.path.exists(csv_path):
        df_curated = pd.read_csv(csv_path)
        print(f"   Source 1 (curated):    {len(df_curated):>6} names")
        all_dfs.append(df_curated)

    # ── Source 2: Kaggle 54K dataset ──
    kaggle_path = os.path.join(DATA_DIR, "kaggle_gender_data.csv")
    if os.path.exists(kaggle_path):
        df_kaggle = pd.read_csv(kaggle_path)
        # Map Gender: 0 → M, 1 → F
        df_kaggle["gender"] = df_kaggle["Gender"].map({0: "M", 1: "F"})
        df_kaggle["name"] = df_kaggle["Name"].astype(str).str.strip().str.title()
        df_kaggle = df_kaggle[["name", "gender"]].dropna()
        # Filter: at least 2 chars, only alphabetic
        df_kaggle = df_kaggle[df_kaggle["name"].str.len() >= 2]
        df_kaggle = df_kaggle[df_kaggle["name"].str.isalpha()]
        print(f"   Source 2 (Kaggle):    {len(df_kaggle):>6} names")
        all_dfs.append(df_kaggle)
    else:
        print("   ⚠️  Kaggle dataset not found.")

    # ── Source 3: GitHub large dataset (~30K names) ──
    github_female = os.path.join(DATA_DIR, "github_female_names.csv")
    github_male = os.path.join(DATA_DIR, "github_male_names.csv")

    if os.path.exists(github_female) and os.path.exists(github_male):
        df_gf = pd.read_csv(github_female)
        df_gm = pd.read_csv(github_male)

        # Drop rows with NaN names
        df_gf = df_gf.dropna(subset=["name"])
        df_gm = df_gm.dropna(subset=["name"])

        # Extract first name only (some entries have full names)
        df_gf["name"] = df_gf["name"].astype(str).apply(
            lambda x: x.strip().split()[0].title() if x.strip() else ""
        )
        df_gm["name"] = df_gm["name"].astype(str).apply(
            lambda x: x.strip().split()[0].title() if x.strip() else ""
        )

        # Standardize gender labels: f→F, m→M
        df_gf["gender"] = "F"
        df_gm["gender"] = "M"

        # Keep only name and gender columns
        df_gf = df_gf[["name", "gender"]]
        df_gm = df_gm[["name", "gender"]]

        # Filter: names must be at least 2 chars, only alphabetic
        df_gf = df_gf[df_gf["name"].str.len() >= 2]
        df_gm = df_gm[df_gm["name"].str.len() >= 2]
        df_gf = df_gf[df_gf["name"].str.isalpha()]
        df_gm = df_gm[df_gm["name"].str.isalpha()]

        print(f"   Source 2 (GitHub F):   {len(df_gf):>6} names")
        print(f"   Source 2 (GitHub M):   {len(df_gm):>6} names")
        all_dfs.extend([df_gf, df_gm])
    else:
        print("   ⚠️  GitHub dataset not found. Run download step first.")

    # ── Source 3: Compound names ──
    compound_male_names = [
        "Chintamani", "Suryamani", "Ratnmani", "Harimani", "Devmani",
        "Motilal", "Jawaharlal", "Bansilal", "Kishanlal", "Shyamlal",
        "Harilal", "Nandlal", "Gulzarilal", "Pannalal", "Dayalal",
        "Vishwanath", "Jagannath", "Badrinath", "Kedarnath", "Ramanath",
        "Shivnath", "Devinath", "Bholanath", "Gopinath", "Ominath",
        "Ramchandra", "Harichandra", "Devchandra", "Sureshchandra",
        "Ramprasad", "Deviprasad", "Krishnaprasad", "Shivprasad",
        "Jaishankar", "Ramshankar", "Shrishankar", "Digshankar",
        "Gopalmohan", "Krishnamohan", "Manmohan", "Ghanshyam",
        "Nandkishore", "Balkishore", "Brijnandkishore",
        "Lakshmikant", "Radhakant", "Jagdishkant",
        "Krishnagopal", "Jaygopal", "Devgopal",
        "Ganapati", "Pashupati", "Senapati", "Brihaspati",
        "Laxminarayan", "Satyanarayan", "Balnarayan",
        "Dharmsagar", "Gyansagar", "Navratan", "Chatratan",
        "Harshavardhana", "Vikramaditya",
        "Ramswarup", "Shyamsundar", "Deshbhushan", "Chandrasekhar",
        "Gangadhar", "Murlidhar", "Balkishan", "Nandkishan",
    ]
    compound_female_names = [
        "Lakshmibai", "Ahilyabai", "Jijabai", "Savitribai", "Ramabai",
        "Anandibai", "Kamalabai", "Sulochanabai",
        "Hemlata", "Shyamlata", "Pushpalata", "Meenalata",
        "Pushpmala", "Ratnamala", "Kamalamala", "Indumala",
        "Shashikala", "Chandrakala", "Indukala", "Urmikala",
        "Mahadevi", "Saraswatidevi", "Parvatidevi", "Lakshmidevi",
        "Saraswati", "Bhagwati", "Parvati", "Gayatri",
        "Rajkumari", "Devkumari", "Balkumari",
        "Rajrani", "Lakshmirani", "Sundarirani",
        "Chandraprabha", "Suryprabha", "Arkaprabha",
        "Surekha", "Nalirekha", "Ramsundari", "Lokasundari",
    ]

    compound_df = pd.DataFrame({
        "name": [n.title() for n in compound_male_names] +
                [n.title() for n in compound_female_names],
        "gender": ["M"] * len(compound_male_names) +
                  ["F"] * len(compound_female_names),
    })
    print(f"   Source 3 (compound):  {len(compound_df):>6} names")
    all_dfs.append(compound_df)

    # ── Merge all sources ──
    df = pd.concat(all_dfs, ignore_index=True)

    # Normalize name casing
    df["name"] = df["name"].str.strip().str.title()

    # Remove entries with titles/prefixes
    title_prefixes = ["Smt", "Shri", "Sri", "Dr", "Mr", "Mrs", "Ms", "Late"]
    for prefix in title_prefixes:
        df = df[~df["name"].str.startswith(prefix + " ", na=False)]

    # For duplicate names with conflicting genders, take the majority vote
    # If exact tie, keep both (it's genuinely ambiguous)
    name_gender_counts = df.groupby(["name", "gender"]).size().reset_index(name="count")
    best_gender = name_gender_counts.sort_values("count", ascending=False).drop_duplicates("name")
    df = best_gender[["name", "gender"]].reset_index(drop=True)

    # Final stats
    n_male = len(df[df["gender"] == "M"])
    n_female = len(df[df["gender"] == "F"])

    # Save
    merged_path = os.path.join(DATA_DIR, "indian_names_large.csv")
    df.to_csv(merged_path, index=False)

    print(f"\n✅ Final merged dataset: {len(df)} unique names")
    print(f"   Male: {n_male}, Female: {n_female}")
    print(f"   Saved to: {merged_path}")

    return df


# ============================================================
# ENHANCED FEATURE ENGINEERING
# ============================================================
def extract_features_v2(name):
    """Extract features including Sanskrit/linguistic origin features."""
    name_lower = name.lower().strip()
    features = {}

    # ── V1 Features (basic) ──
    features["length"] = len(name_lower)
    features["log_length"] = np.log1p(len(name_lower))

    # Last N characters
    for n in [1, 2, 3]:
        suffix = name_lower[-n:] if len(name_lower) >= n else name_lower
        for c in string.ascii_lowercase:
            features[f"last{n}_{c}"] = 1 if c in suffix else 0

    # First N characters
    for n in [1, 2]:
        prefix = name_lower[:n] if len(name_lower) >= n else name_lower
        for c in string.ascii_lowercase:
            features[f"first{n}_{c}"] = 1 if c in prefix else 0

    # Vowel features
    vowels = sum(1 for c in name_lower if c in "aeiou")
    consonants = sum(1 for c in name_lower if c in string.ascii_lowercase and c not in "aeiou")
    features["vowel_count"] = vowels
    features["consonant_count"] = consonants
    features["vowel_ratio"] = vowels / max(len(name_lower), 1)
    features["consonant_ratio"] = consonants / max(len(name_lower), 1)

    # Ending patterns
    features["ends_with_a"] = 1 if name_lower.endswith("a") else 0
    features["ends_with_i"] = 1 if name_lower.endswith("i") else 0
    features["ends_with_e"] = 1 if name_lower.endswith("e") else 0
    features["ends_with_vowel"] = 1 if name_lower[-1] in "aeiou" else 0
    features["ends_with_n"] = 1 if name_lower.endswith("n") else 0
    features["ends_with_m"] = 1 if name_lower.endswith("m") else 0
    features["ends_with_sh"] = 1 if name_lower.endswith("sh") else 0
    features["ends_with_th"] = 1 if name_lower.endswith("th") else 0

    for c in "aeiou":
        features[f"has_{c}"] = 1 if c in name_lower else 0

    # ── V2: SANSKRIT / LINGUISTIC FEATURES ──

    # 1. Sanskrit gender score (the key new feature)
    # Shift from [-1, 1] → [0, 2] so MultinomialNB can handle it
    raw_score = sanskrit_gender_score(name)
    features["sanskrit_gender_score"] = raw_score + 1.0  # now [0, 2]
    features["sanskrit_masculine"] = max(0, raw_score)    # [0, 1]
    features["sanskrit_feminine"] = max(0, -raw_score)    # [0, 1]

    # 2. Sanskrit-specific suffix patterns
    for suffix in ["ita", "ika", "ini", "ila", "isha", "usha", "ati", "anti"]:
        features[f"sans_fem_{suffix}"] = 1 if name_lower.endswith(suffix) else 0

    for suffix in ["esh", "endra", "anth", "deep", "dev", "pal", "raj",
                    "bir", "jit", "nath", "kar", "man", "van"]:
        features[f"sans_masc_{suffix}"] = 1 if name_lower.endswith(suffix) else 0

    # 3. Sanskrit compound word decomposition (samāsa)
    compound_word, compound_gender, _ = decompose_compound(name)
    features["compound_found"] = 1 if compound_word is not None else 0
    features["compound_masculine"] = 1 if compound_gender == "M" else 0
    features["compound_feminine"] = 1 if compound_gender == "F" else 0
    features["compound_ambiguous"] = 1 if compound_gender == "A" else 0
    features["compound_word_len"] = len(compound_word) if compound_word else 0

    # 4. Specific compound/honorific word presence
    features["has_devi"] = 1 if "devi" in name_lower else 0
    features["has_kumari"] = 1 if "kumari" in name_lower else 0
    features["has_priya"] = 1 if "priya" in name_lower else 0
    features["has_lakshmi"] = 1 if "lakshmi" in name_lower or "laxmi" in name_lower else 0
    features["has_rani"] = 1 if "rani" in name_lower else 0
    features["has_kumar"] = 1 if name_lower.endswith("kumar") else 0
    features["has_ram"] = 1 if "ram" in name_lower and not name_lower.endswith("rama") else 0
    features["has_dev"] = 1 if "dev" in name_lower else 0
    features["has_mani"] = 1 if "mani" in name_lower else 0
    features["has_lal"] = 1 if name_lower.endswith("lal") else 0
    features["has_nath"] = 1 if "nath" in name_lower else 0
    features["has_prasad"] = 1 if "prasad" in name_lower else 0
    features["has_shankar"] = 1 if "shankar" in name_lower else 0
    features["has_narayan"] = 1 if "narayan" in name_lower else 0
    features["has_bai"] = 1 if name_lower.endswith("bai") else 0
    features["has_vati"] = 1 if name_lower.endswith("vati") or name_lower.endswith("wati") else 0

    # 4. Consonant cluster at end (masculine signal in Sanskrit)
    if len(name_lower) >= 2:
        features["consonant_cluster_end"] = 1 if (
            name_lower[-1] not in "aeiou" and name_lower[-2] not in "aeiou"
        ) else 0
    else:
        features["consonant_cluster_end"] = 0

    # 5. Aspirated consonant ending (masculine in Hindi: -sh, -th, -kh, -ph, -ch, -bh)
    aspirated = ["sh", "th", "kh", "ph", "ch", "bh", "dh", "gh"]
    features["aspirated_ending"] = 1 if any(name_lower.endswith(a) for a in aspirated) else 0

    # 6. Language origin features
    origins = detect_language_origin(name)
    for origin, score in origins.items():
        features[f"origin_{origin}"] = score

    # 7. Syllable count estimation (vowel clusters)
    syllables = 0
    prev_vowel = False
    for c in name_lower:
        if c in "aeiou":
            if not prev_vowel:
                syllables += 1
            prev_vowel = True
        else:
            prev_vowel = False
    features["syllable_count"] = syllables

    # 8. Double vowel patterns (common in Hindi feminine names: ee, aa, oo)
    features["has_double_aa"] = 1 if "aa" in name_lower else 0
    features["has_double_ee"] = 1 if "ee" in name_lower else 0
    features["has_double_oo"] = 1 if "oo" in name_lower else 0

    return features


# ============================================================
# MODEL TRAINING
# ============================================================
def train_models(features_df, labels):
    """Train and compare models (same structure as v1)."""
    print("\n" + "="*60)
    print("🧠 STEP 4: Model Training (v2 — with Sanskrit features)")
    print("="*60)

    le = LabelEncoder()
    y = le.fit_transform(labels)

    X_train, X_test, y_train, y_test = train_test_split(
        features_df, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(f"\n📊 Split: Train={len(X_train)}, Test={len(X_test)}")
    print(f"   Total features: {features_df.shape[1]}")

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=300, max_depth=20, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=300, max_depth=6, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }

    results = {}
    trained_models = {}

    print("\n" + "-"*60)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1 Score':>10} {'CV Mean':>10}")
    print("-"*60)

    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model

        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")
        cv_scores = cross_val_score(model, features_df, y, cv=5, scoring="accuracy")
        cv_mean = cv_scores.mean()

        results[name] = {
            "accuracy": acc, "f1": f1, "cv_mean": cv_mean,
            "cv_std": cv_scores.std(), "y_pred": y_pred, "y_proba": y_proba,
        }

        print(f"{name:<25} {acc:>10.4f} {f1:>10.4f} {cv_mean:>10.4f}")

    print("-"*60)

    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best_model = trained_models[best_name]
    print(f"\n🏆 Best Model: {best_name} (CV Accuracy: {results[best_name]['cv_mean']:.4f})")

    return trained_models, results, best_name, best_model, le, X_test, y_test


# ============================================================
# EVALUATION
# ============================================================
def evaluate(trained_models, results, best_name, le, X_test, y_test, features_df):
    """Generate evaluation with v1 vs v2 comparison."""
    print("\n" + "="*60)
    print("📈 STEP 5: Evaluation (v1 vs v2 Comparison)")
    print("="*60)

    # Classification report
    print(f"\n📋 Classification Report — {best_name}:")
    print(classification_report(y_test, results[best_name]["y_pred"],
                                target_names=le.classes_))

    # Model comparison chart
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    model_names = list(results.keys())
    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    for idx, (metric, title) in enumerate([
        ("accuracy", "Test Accuracy"), ("f1", "F1 Score"), ("cv_mean", "5-Fold CV")
    ]):
        values = [results[m][metric] for m in model_names]
        bars = axes[idx].bar(model_names, values, color=colors, edgecolor="black")
        axes[idx].set_title(title, fontweight="bold", fontsize=14)
        axes[idx].set_ylim(0.5, 1.0)
        axes[idx].tick_params(axis="x", rotation=20)
        for bar, val in zip(bars, values):
            axes[idx].text(bar.get_x() + bar.get_width()/2, val + 0.005,
                           f"{val:.3f}", ha="center", fontweight="bold", fontsize=10)

    plt.suptitle("Model Comparison (v2 — with Sanskrit Features)",
                 fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison_v2.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Confusion matrix
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, results[best_name]["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_,
                annot_kws={"size": 16})
    ax.set_title(f"Confusion Matrix — {best_name} (v2)", fontweight="bold", fontsize=14)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix_v2.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # ROC Curve
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, res) in enumerate(results.items()):
        if res["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            auc = roc_auc_score(y_test, res["y_proba"])
            ax.plot(fpr, tpr, color=colors[i], linewidth=2,
                    label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_title("ROC Curves (v2)", fontweight="bold", fontsize=14)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves_v2.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Feature importance — highlight Sanskrit features
    best_model = trained_models[best_name]
    if hasattr(best_model, "feature_importances_"):
        feat_imp = pd.Series(best_model.feature_importances_,
                             index=features_df.columns).nlargest(30)

        fig, ax = plt.subplots(figsize=(12, 10))
        bar_colors = []
        for feat in feat_imp.index:
            if feat.startswith("sans_") or feat == "sanskrit_gender_score":
                bar_colors.append("#e74c3c")  # Red for Sanskrit features
            elif feat.startswith("origin_"):
                bar_colors.append("#2ecc71")  # Green for origin features
            else:
                bar_colors.append("#3498db")  # Blue for v1 features

        feat_imp.plot(kind="barh", ax=ax, color=bar_colors, edgecolor="black")
        ax.set_title(f"Top 30 Features — {best_name}\n"
                     f"🔵 Basic | 🔴 Sanskrit Grammar | 🟢 Language Origin",
                     fontweight="bold", fontsize=14)
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance_v2.png"),
                    dpi=150, bbox_inches="tight")
        plt.close()

        # Print Sanskrit feature rankings
        print("\n🕉️  Sanskrit/Linguistic Feature Importance:")
        sanskrit_feats = {k: v for k, v in feat_imp.items()
                         if k.startswith("sans_") or k == "sanskrit_gender_score"
                         or k.startswith("origin_")}
        if sanskrit_feats:
            for feat, imp in sorted(sanskrit_feats.items(), key=lambda x: -x[1]):
                print(f"   {feat}: {imp:.4f}")
        else:
            print("   (Sanskrit features not in top 30 — basic features dominate)")

    # Sanskrit analogy explanation
    print("\n" + "="*60)
    print("🕉️  SANSKRIT GRAMMAR → NAME GENDER ANALOGY")
    print("="*60)
    print("""
    In Sanskrit grammar, nouns have 3 genders, and the ending
    determines gender — the SAME pattern carries into modern
    Indian names:

    ┌─────────────────────────────────────────────────────────┐
    │  SANSKRIT RULE          → INDIAN NAME PATTERN           │
    ├─────────────────────────────────────────────────────────┤
    │  Feminine (-ā/ī/ū)     → Sunita, Kavita, Shruti, Gauri│
    │  Masculine (consonant) → Rajesh, Suresh, Vikram, Arjun │
    │  -endra (lord of)      → Mahendra, Narendra, Devendra  │
    │  -esh (lord/god)       → Ramesh, Suresh, Ganesh        │
    │  -dev (divine)         → Baldev, Hardev, Sukhdev       │
    │  -ita (past participle)→ Sunita, Anita, Kavita (fem.)  │
    │  -ika (diminutive fem) → Deepika, Radhika, Chandrika   │
    │  -ini (feminine form)  → Rukmini, Nalini, Rohini       │
    └─────────────────────────────────────────────────────────┘

    This is why the model's top features (ends_with_vowel,
    vowel_ratio, suffix patterns) work — they're detecting
    these ancient Sanskrit grammar rules embedded in names!
    """)

    print(f"📁 All v2 plots saved to: {OUTPUT_DIR}/")


# ============================================================
# PREDICTIONS
# ============================================================
def predict_gender(name, model, le):
    """Predict gender with Sanskrit analysis."""
    features = extract_features_v2(name)
    features_df = pd.DataFrame([features])
    pred = model.predict(features_df)[0]
    proba = model.predict_proba(features_df)[0]
    gender = le.inverse_transform([pred])[0]
    confidence = max(proba) * 100
    return gender, confidence


def demo_predictions(model, le):
    """Run predictions with Sanskrit analysis."""
    print("\n" + "="*60)
    print("🔮 STEP 6: Predictions with Sanskrit Analysis")
    print("="*60)

    test_groups = {
        "Sanskrit Feminine (-ita/-ika/-ini)": [
            "Sunita", "Kavita", "Deepika", "Radhika", "Rukmini",
            "Nalini", "Nandini", "Chandrika", "Mohini", "Shalini"
        ],
        "Sanskrit Masculine (-esh/-endra/-dev)": [
            "Rajesh", "Suresh", "Mahendra", "Narendra", "Devendra",
            "Ganesh", "Ramesh", "Dinesh", "Baldev", "Mahadev"
        ],
        "Hindi Names (vowel ending = fem)": [
            "Pooja", "Asha", "Nisha", "Riya", "Shreya",
            "Arjun", "Vikram", "Rohit", "Rahul", "Karan"
        ],
        "User Test + Ambiguous": [
            "Suryansh", "Kiran", "Suman", "Harpreet", "Simran",
            "Navjot", "Priya", "Aditya", "Ishaan", "Tanvi"
        ],
    }

    for category, names in test_groups.items():
        print(f"\n{'─'*50}")
        print(f"  {category}")
        print(f"{'─'*50}")
        for name in names:
            gender, confidence = predict_gender(name, model, le)
            gender_label = "♂ Male" if gender == "M" else "♀ Female"
            sans_score = sanskrit_gender_score(name)
            sans_label = "M" if sans_score > 0 else ("F" if sans_score < 0 else "?")
            bar = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
            print(f"  {name:<15} → {gender_label:<12} [{bar}] {confidence:5.1f}%  "
                  f"(Sanskrit: {sans_label}, score:{sans_score:+.2f})")


def save_model(model, le):
    """Save v2 model."""
    model_path = os.path.join(MODEL_DIR, "gender_model_v2.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder_v2.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(le_path, "wb") as f:
        pickle.dump(le, f)
    print(f"\n💾 v2 Model saved to: {model_path}")


def load_model():
    """Load v2 model."""
    model_path = os.path.join(MODEL_DIR, "gender_model_v2.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder_v2.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    return model, le


# ============================================================
# MAIN
# ============================================================
def main():
    print("╔" + "═"*58 + "╗")
    print("║   GENDER PREDICTION MODEL v2                             ║")
    print("║   With Sanskrit / Hindi Linguistic Analysis              ║")
    print("╚" + "═"*58 + "╝")

    # Step 1: Load data
    df = create_dataset()
    if df is None:
        return

    # Step 2: Feature engineering (v2)
    print("\n" + "="*60)
    print("⚙️  STEP 3: Feature Engineering (v2 — Sanskrit Enhanced)")
    print("="*60)
    feature_dicts = df["name"].apply(extract_features_v2).tolist()
    features_df = pd.DataFrame(feature_dicts)
    print(f"✅ Extracted {features_df.shape[1]} features (v1 had 164)")
    print(f"   New: Sanskrit gender score, suffix patterns, origin detection,")
    print(f"   aspirated endings, syllable count, compound word markers")

    # Step 3: Train
    trained_models, results, best_name, best_model, le, X_test, y_test = \
        train_models(features_df, df["gender"])

    # Step 4: Evaluate
    evaluate(trained_models, results, best_name, le, X_test, y_test, features_df)

    # Step 5: Demo
    demo_predictions(best_model, le)

    # Save
    save_model(best_model, le)

    print("\n" + "="*60)
    print("✅ v2 PIPELINE COMPLETE!")
    print("="*60)


if __name__ == "__main__":
    main()
