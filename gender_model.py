#!/usr/bin/env python3
"""
Gender Prediction Model from Indian Names
==========================================
End-to-end ML pipeline:
  1. Generate curated Indian names dataset
  2. EDA & visualization
  3. Feature engineering
  4. Multi-model training & comparison
  5. Evaluation & prediction

Usage:
  python3 gender_model.py
"""

import os
import random
import string
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve, f1_score
)
from sklearn.pipeline import Pipeline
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
# STEP 1: CURATED INDIAN NAMES DATASET
# ============================================================
def create_dataset():
    """Create a curated Indian names dataset with gender labels."""
    print("\n" + "="*60)
    print("📦 STEP 1: Creating Indian Names Dataset")
    print("="*60)

    # Comprehensive list of Indian male names
    male_names = [
        # Common Hindi male names
        "Aarav", "Aakash", "Aadil", "Aahan", "Aamir", "Aashish", "Abhay", "Abhi",
        "Abhijit", "Abhilash", "Abhimanyu", "Abhinav", "Abhishek", "Achyut", "Adarsh",
        "Aditya", "Agastya", "Ajay", "Ajit", "Akash", "Akhil", "Akshay", "Akshat",
        "Alok", "Aman", "Amardeep", "Ambar", "Amit", "Amitabh", "Amol", "Amrit",
        "Anand", "Ananth", "Angad", "Anil", "Aniket", "Animesh", "Anish", "Anjum",
        "Ankit", "Ankur", "Anoop", "Ansh", "Anshul", "Anshuman", "Anuj", "Anurag",
        "Apoorv", "Arhan", "Arjun", "Arnav", "Arun", "Arvind", "Ashish", "Ashok",
        "Ashwin", "Atal", "Atharv", "Atul", "Avnish", "Ayaan", "Ayush",
        "Badal", "Bala", "Balaji", "Balbir", "Baldev", "Balkishan", "Balraj", "Bankim",
        "Bhaskar", "Bharat", "Bhavin", "Bhupesh", "Bijoy", "Bikram", "Birendra",
        "Bishan", "Brahma", "Brij", "Brijesh", "Brijmohan",
        "Chaitanya", "Chakradhar", "Chaman", "Chandar", "Chandrakant", "Charan",
        "Chetan", "Chirag", "Chitresh",
        "Dabeet", "Daksh", "Dalip", "Daman", "Damodar", "Darshan", "Darpan",
        "Deepak", "Deepansh", "Dev", "Devang", "Devendra", "Devesh", "Dhananjay",
        "Dhanush", "Dharmendra", "Dheeraj", "Dhiren", "Dhruv", "Dilip", "Dinesh",
        "Divyansh", "Dushyant",
        "Ekansh", "Eklavya", "Eshan",
        "Faiz", "Farhan", "Firoz", "Faisal",
        "Gagan", "Gajendra", "Ganesh", "Gaurav", "Gautam", "Girdhar", "Girish",
        "Gopal", "Govind", "Gulshan", "Gunjan", "Gurpreet", "Gyanesh",
        "Hansraj", "Hardik", "Hariom", "Harish", "Harshad", "Harshit", "Hemant",
        "Himanshu", "Hitesh", "Hrithik", "Hukum",
        "Ishan", "Ishaan", "Ishwar",
        "Jagdish", "Jai", "Jaidev", "Jatin", "Jayant", "Jayesh", "Jeevan",
        "Jigar", "Jitendra", "Jugal",
        "Kabir", "Kailash", "Kamal", "Kamesh", "Kanav", "Kanha", "Kapil", "Karan",
        "Kartik", "Kartikeya", "Kaushik", "Kavish", "Kedar", "Keshav", "Ketan",
        "Kishore", "Krishna", "Krishnakant", "Kunal", "Kunj", "Kushal",
        "Lakshman", "Lakshya", "Lalit", "Lavish", "Lokesh",
        "Madan", "Madhav", "Mahendra", "Mahesh", "Mainak", "Manas", "Manav",
        "Mandeep", "Manish", "Manoj", "Mayank", "Mihir", "Milind", "Mohit",
        "Mohan", "Mrinal", "Mukesh", "Mukul", "Murtaza", "Mustafa",
        "Nagesh", "Nakul", "Naman", "Naresh", "Narendra", "Naveen", "Navin",
        "Neeraj", "Nihal", "Nikhil", "Nilesh", "Niraj", "Nirmal", "Nishant",
        "Nishith", "Nitesh", "Nitin",
        "Om", "Omkar", "Onkar",
        "Pallav", "Pankaj", "Parag", "Param", "Parth", "Pawan", "Piyush",
        "Pradeep", "Prakash", "Pramod", "Pranav", "Prashant", "Pratik",
        "Praveen", "Prem", "Pritam", "Prithvi", "Puneet", "Pushkar",
        "Raghav", "Raghunath", "Rahul", "Raj", "Rajat", "Rajendra", "Rajesh",
        "Rajiv", "Rakesh", "Ram", "Ramesh", "Ranbir", "Ranveer", "Ratan",
        "Ravi", "Ravindra", "Reyansh", "Rishabh", "Ritesh", "Ritwik", "Rohit",
        "Roshan", "Rudra", "Rupesh",
        "Sachin", "Samar", "Sameer", "Sandeep", "Sanjay", "Sanjiv", "Sankalp",
        "Santosh", "Saransh", "Sarthak", "Satish", "Satyam", "Saurabh", "Shaan",
        "Sharad", "Shashank", "Shashwat", "Shekhar", "Shivam", "Shubham",
        "Shyam", "Siddharth", "Soham", "Sohan", "Somesh", "Subhash", "Sudhir",
        "Sumit", "Sundar", "Sunil", "Suraj", "Suresh", "Surya", "Swapnil",
        "Tarun", "Tejas", "Tilak", "Tushar", "Trilok",
        "Udai", "Uday", "Ujjwal", "Umesh", "Utsav", "Uttam",
        "Vaibhav", "Vamsi", "Varun", "Vedant", "Veer", "Venkat", "Vijay",
        "Vikas", "Vikram", "Vikrant", "Vinay", "Vineet", "Vinod", "Vipin",
        "Vipul", "Viraj", "Virat", "Vishal", "Vishnu", "Vivaan", "Vivek",
        "Yash", "Yashwant", "Yogendra", "Yogesh", "Yuvan", "Yuvraj",
        "Zeeshan", "Zubin",
        # South Indian male names
        "Aravind", "Ashwin", "Balakrishnan", "Chandrasekar", "Dakshinamurthy",
        "Easwaran", "Ganeshkumar", "Hariharan", "Ilango", "Jagannath",
        "Kalyanasundaram", "Lakshmi Narasimhan", "Madhavan", "Nagarajan",
        "Padmanabhan", "Raghavan", "Saravanan", "Thiagarajan", "Udhayakumar",
        "Venkataraman", "Venkatesan", "Krishnamurthy", "Gopalakrishnan",
        "Ramachandran", "Sundaramurthy", "Thirumalai", "Anbazhagan",
        "Balasubramanian", "Chidambaram", "Dhanasekaran", "Ezhilarasan",
        "Gnanavel", "Karthikeyan", "Muruganandam", "Natarajan", "Palaniappan",
        "Rajagopal", "Shanmugam", "Subramaniam", "Thangaraj", "Velmurugan",
        # Bengali male names
        "Abhijeet", "Arnab", "Biswajit", "Chiranjib", "Debashish", "Dipankar",
        "Indrajit", "Joydeep", "Kaushik", "Mainak", "Partha", "Prasenjit",
        "Prithviraj", "Prosenjit", "Rajdeep", "Rupak", "Saugata", "Shekhar",
        "Sourav", "Subhajit", "Subrata", "Sujoy", "Sukumar", "Tamal", "Tapan",
        "Tarun", "Uttam",
        # Punjabi male names
        "Amarjit", "Avtaar", "Bhagat", "Bikramjit", "Charanjit", "Daljit",
        "Devinder", "Gurbir", "Gurcharan", "Gurdas", "Gurdeep", "Gurinder",
        "Gursimran", "Harbhajan", "Hardeep", "Harinder", "Harmeet", "Harpal",
        "Harpreet", "Inderjit", "Jagjit", "Jaspreet", "Joginder", "Kuldeep",
        "Lakhwinder", "Manmohan", "Manpreet", "Navjit", "Paramjit", "Rajinder",
        "Ranjit", "Satinder", "Sukhbir", "Sukhdev", "Surinder", "Tajinder",
        # Gujarati male names
        "Alpesh", "Bhargav", "Chintan", "Dhaval", "Falgun", "Haresh","Hiren",
        "Jignesh", "Kamlesh", "Kalpesh", "Mihir", "Mitesh", "Mukund", "Paresh",
        "Pritesh", "Rajesh", "Rakesh", "Sagar", "Samir", "Utsav", "Vatsal",
        # Marathi male names
        "Ameya", "Atharva", "Chinmay", "Digambar", "Ganpat", "Gauri Shankar",
        "Hemant", "Kiran", "Nandkishore", "Omkar", "Pandurang", "Sachin",
        "Shridhar", "Sumedh", "Tanmay", "Tejas", "Vinayak",
        # Additional common male names
        "Abbas", "Abdul", "Adnan", "Ahmad", "Ali", "Altaf", "Arif", "Asif",
        "Aziz", "Bilal", "Danish", "Ehsan", "Feroz", "Ghulam", "Habib",
        "Haider", "Hamza", "Hasan", "Imran", "Irfan", "Ismail", "Junaid",
        "Khalid", "Mansoor", "Mohammed", "Nadeem", "Nasir", "Omar", "Parvez",
        "Rafiq", "Rashid", "Rizwan", "Saeed", "Salim", "Sameer", "Shahid",
        "Shakil", "Sharif", "Shoaib", "Tariq", "Waqar", "Wasim", "Yusuf", "Zaheer",
    ]

    # Comprehensive list of Indian female names
    female_names = [
        # Common Hindi female names
        "Aadhya", "Aahana", "Aakriti", "Aaliya", "Aanchal", "Aaradhya", "Aarti",
        "Aashi", "Aastha", "Abha", "Aditi", "Ahana", "Aishwarya", "Akanksha",
        "Akshara", "Alka", "Amisha", "Amita", "Amrapali", "Anamika", "Ananya",
        "Anchal", "Anisha", "Anjali", "Ankita", "Annapurna", "Anshika", "Anu",
        "Anuja", "Anupama", "Anusha", "Anuradha", "Aparna", "Archana", "Aruna",
        "Asha", "Ashima", "Astha", "Avani", "Avni", "Ayesha",
        "Babita", "Bandana", "Bhagyashree", "Bharti", "Bhumika", "Bhavna",
        "Bhawana", "Bindu", "Bimla", "Brinda",
        "Champa", "Chanchal", "Chanda", "Chandani", "Chandni", "Charu", "Chhavi",
        "Chetna", "Chitra", "Chitrangada",
        "Damini", "Darshana", "Deepa", "Deepika", "Deepti", "Devi", "Devika",
        "Dhara", "Disha", "Divya", "Divyanka", "Durga",
        "Ekta", "Esha", "Ela",
        "Falguni", "Farida", "Fatima",
        "Gauri", "Gayatri", "Geeta", "Gita", "Gouri", "Gunjan",
        "Hansa", "Harini", "Harsha", "Heena", "Hema", "Hemani", "Himani",
        "Hina", "Hiral", "Honey",
        "Indira", "Indrani", "Ira", "Isha", "Ishani", "Ishita", "Iti",
        "Jagriti", "Janhvi", "Jasmine", "Jayanti", "Jaya", "Jhanvi", "Jiya",
        "Jyoti", "Jyotsna",
        "Kaavya", "Kajal", "Kajol", "Kalpana", "Kamini", "Kamla", "Kanchan",
        "Kangana", "Kanika", "Karuna", "Kashish", "Kaveri", "Kavita", "Kiran",
        "Kirti", "Komal", "Kratika", "Kriti", "Krithika", "Kumari", "Kusum",
        "Lakshmi", "Lalita", "Lata", "Latika", "Lavanya", "Laxmi", "Leela",
        "Lekha", "Lina",
        "Madhavi", "Madhuri", "Mahima", "Mala", "Malini", "Manaswi", "Manisha",
        "Manjari", "Manjula", "Meena", "Meenakshi", "Megha", "Meghna", "Mira",
        "Mitali", "Mohini", "Mona", "Monika", "Mrinalini", "Mukti", "Muskaan",
        "Naina", "Nalini", "Namrata", "Nandini", "Nandita", "Natasha", "Neelam",
        "Neepa", "Neetu", "Neha", "Nidhi", "Nikita", "Nila", "Nilima",
        "Nimisha", "Nirali", "Nirmala", "Nisha", "Nishtha", "Niti", "Nitya",
        "Noor", "Nupur",
        "Padma", "Padmini", "Pallavi", "Pankaja", "Paridhi", "Parvati",
        "Payel", "Pooja", "Poonam", "Prachi", "Pragya", "Pratibha", "Pratima",
        "Preeti", "Prerna", "Priti", "Priya", "Priyanshi", "Priyanka", "Puja",
        "Purvi", "Pushpa", "Purnima",
        "Rachana", "Rachita", "Radhika", "Rajani", "Rajeshwari", "Rakhee",
        "Raksha", "Rama", "Ramya", "Rani", "Ranjana", "Rashmi", "Rashi",
        "Ratna", "Reema", "Rekha", "Renu", "Reva", "Richa", "Ridhi", "Rinki",
        "Rishika", "Rita", "Ritika", "Ritu", "Riya", "Rohini", "Roshni",
        "Ruchi", "Ruhi", "Rujuta", "Rupa", "Rupali",
        "Sabina", "Sadhana", "Sakshi", "Saloni", "Sangeeta", "Sanjana",
        "Sapna", "Saraswati", "Sarita", "Saroj", "Savita", "Seema", "Shabnam",
        "Shakuntala", "Shalini", "Shanti", "Sharada", "Sharmila", "Shashi",
        "Sheetal", "Shikha", "Shilpa", "Shipra", "Shraddha", "Shradha",
        "Shree", "Shreya", "Shriya", "Shruti", "Shubhangi", "Shweta", "Simran",
        "Smita", "Smriti", "Sneha", "Sohini", "Sonali", "Sonam", "Sonal",
        "Sonia", "Subhadra", "Sudha", "Suhani", "Sujata", "Sulekha", "Suman",
        "Sumitra", "Sunaina", "Sunita", "Supriya", "Surbhi", "Suruchi",
        "Sushma", "Swara", "Swati", "Sweta",
        "Tanisha", "Tanu", "Tanvi", "Tanya", "Tara", "Tarini", "Tejaswini",
        "Tina", "Trisha", "Tulsi",
        "Udita", "Uma", "Unnati", "Urvashi", "Usha", "Uttara",
        "Vaani", "Vaishali", "Vaishnavi", "Vandana", "Vanita", "Varsha",
        "Vasudha", "Vasundhara", "Vedika", "Veena", "Vibha", "Vidya",
        "Vimala", "Vinita", "Vrinda",
        "Yamini", "Yashoda", "Yasmin", "Yukti",
        "Zahira", "Zara", "Zeal", "Zoya",
        # South Indian female names
        "Ahalya", "Amudha", "Bhuvaneshwari", "Chandra", "Deivanai",
        "Gowri", "Janani", "Kalaivani", "Kavitha", "Lakshmi Priya",
        "Mahalakshmi", "Meenalochini", "Nandhini", "Nithya", "Oviya",
        "Pavithra", "Preethi", "Revathi", "Saranya", "Selvakumari",
        "Shobana", "Sridevi", "Suganya", "Tamilselvi", "Vanathi",
        "Vennila", "Vijayalakshmi", "Aishwaryaa", "Dhivya", "Iswarya",
        "Kalpana", "Malathi", "Niranjana", "Parimala", "Rajalakshmi",
        "Sivakami", "Thenmozhi", "Vasanthi", "Yamuna",
        # Bengali female names
        "Adrija", "Aisharya", "Arunima", "Basudha", "Chandrani",
        "Deboshree", "Gargi", "Indrani", "Jhilik", "Kakoli",
        "Lopamudra", "Mahua", "Medha", "Moumita", "Nabaneeta",
        "Paromita", "Priyanka", "Rishita", "Rituparna", "Rumpa",
        "Satabdi", "Sharmistha", "Shomili", "Sotabdi", "Sucharita",
        "Tanusree", "Tithi", "Urmi",
        # Punjabi female names
        "Amanpreet", "Baljit", "Charanjeet", "Davinder", "Harleen",
        "Harpreet", "Jasmeet", "Jasleen", "Jaswinder", "Kamalpreet",
        "Kulwinder", "Lovepreet", "Manmeet", "Navjot", "Navneet",
        "Prabhjot", "Rajwinder", "Satnam", "Simranjeet", "Sukhleen",
        # Gujarati female names
        "Ami", "Bansari", "Darshana", "Hemal", "Isha",
        "Janki", "Khushbu", "Maitri", "Niyati", "Palak",
        "Riddhi", "Siddhi", "Swara", "Urja", "Vaidehi",
        # Muslim female names
        "Aafreen", "Aasiya", "Aliya", "Amina", "Bushra",
        "Dilshad", "Farhana", "Gulnaz", "Haseena", "Husna",
        "Ifra", "Jahanara", "Kahkashan", "Lubna", "Mumtaz",
        "Naaz", "Nafisa", "Nasreen", "Parveen", "Qudsia",
        "Rehana", "Ruksana", "Sabah", "Tahira", "Uzma",
        "Wahida", "Yasmeen", "Zeenat", "Zubaida",
    ]

    # Remove duplicates
    male_names = list(set([n.strip().title() for n in male_names]))
    female_names = list(set([n.strip().title() for n in female_names]))

    # Build dataframe
    male_df = pd.DataFrame({"name": male_names, "gender": "M"})
    female_df = pd.DataFrame({"name": female_names, "gender": "F"})
    df = pd.concat([male_df, female_df], ignore_index=True)

    # Augment: create name variants (without title/honorific changes)
    augmented = []
    for _, row in df.iterrows():
        name = row["name"]
        gender = row["gender"]
        augmented.append({"name": name, "gender": gender})

        # Lowercase variant
        augmented.append({"name": name.lower(), "gender": gender})

        # If name has >4 chars, create shortened version
        if len(name) > 4:
            augmented.append({"name": name[:len(name)-1], "gender": gender})

        # Common nickname patterns
        if len(name) > 5:
            augmented.append({"name": name[:4], "gender": gender})

    df = pd.DataFrame(augmented).drop_duplicates(subset=["name"]).reset_index(drop=True)

    # Save dataset
    csv_path = os.path.join(DATA_DIR, "indian_names.csv")
    df.to_csv(csv_path, index=False)

    print(f"✅ Dataset created with {len(df)} names")
    print(f"   Male: {len(df[df['gender']=='M'])}, Female: {len(df[df['gender']=='F'])}")
    print(f"   Saved to: {csv_path}")

    return df


# ============================================================
# STEP 2: EXPLORATORY DATA ANALYSIS
# ============================================================
def run_eda(df):
    """Generate EDA visualizations."""
    print("\n" + "="*60)
    print("📊 STEP 2: Exploratory Data Analysis")
    print("="*60)

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams["figure.figsize"] = (12, 6)
    plt.rcParams["font.size"] = 12

    # 1. Gender distribution
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Bar chart
    gender_counts = df["gender"].value_counts()
    colors = ["#3498db", "#e74c3c"]
    gender_counts.plot(kind="bar", ax=axes[0], color=colors, edgecolor="black")
    axes[0].set_title("Gender Distribution", fontweight="bold", fontsize=14)
    axes[0].set_xlabel("Gender")
    axes[0].set_ylabel("Count")
    axes[0].set_xticklabels(["Male", "Female"], rotation=0)
    for i, v in enumerate(gender_counts.values):
        axes[0].text(i, v + 10, str(v), ha="center", fontweight="bold")

    # 2. Name length distribution by gender
    df["name_len"] = df["name"].str.len()
    for g, color, label in [("M", "#3498db", "Male"), ("F", "#e74c3c", "Female")]:
        subset = df[df["gender"] == g]["name_len"]
        axes[1].hist(subset, bins=20, alpha=0.6, color=color, label=label, edgecolor="black")
    axes[1].set_title("Name Length Distribution", fontweight="bold", fontsize=14)
    axes[1].set_xlabel("Name Length (characters)")
    axes[1].set_ylabel("Frequency")
    axes[1].legend()

    # 3. Last character distribution
    df["last_char"] = df["name"].str[-1].str.lower()
    last_char_gender = df.groupby(["last_char", "gender"]).size().unstack(fill_value=0)
    top_chars = last_char_gender.sum(axis=1).nlargest(15).index
    last_char_gender.loc[top_chars].plot(kind="bar", ax=axes[2], color=colors, edgecolor="black")
    axes[2].set_title("Top 15 Last Characters by Gender", fontweight="bold", fontsize=14)
    axes[2].set_xlabel("Last Character")
    axes[2].set_ylabel("Count")
    axes[2].legend(["Male", "Female"])
    axes[2].tick_params(axis="x", rotation=0)

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_overview.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Vowel ratio analysis
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    def vowel_ratio(name):
        name = name.lower()
        if len(name) == 0:
            return 0
        vowels = sum(1 for c in name if c in "aeiou")
        return vowels / len(name)

    df["vowel_ratio"] = df["name"].apply(vowel_ratio)

    for g, color, label in [("M", "#3498db", "Male"), ("F", "#e74c3c", "Female")]:
        subset = df[df["gender"] == g]["vowel_ratio"]
        axes[0].hist(subset, bins=20, alpha=0.6, color=color, label=label, edgecolor="black")
    axes[0].set_title("Vowel Ratio Distribution", fontweight="bold", fontsize=14)
    axes[0].set_xlabel("Vowel Ratio")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    # 5. Ending with vowel
    df["ends_vowel"] = df["name"].str[-1].str.lower().isin(list("aeiou")).astype(int)
    vowel_end_pct = df.groupby("gender")["ends_vowel"].mean() * 100
    vowel_end_pct.plot(kind="bar", ax=axes[1], color=colors, edgecolor="black")
    axes[1].set_title("% Names Ending with Vowel", fontweight="bold", fontsize=14)
    axes[1].set_xlabel("Gender")
    axes[1].set_ylabel("Percentage (%)")
    axes[1].set_xticklabels(["Female", "Male"], rotation=0)
    for i, v in enumerate(vowel_end_pct.values):
        axes[1].text(i, v + 1, f"{v:.1f}%", ha="center", fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "eda_features.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # Print key stats
    print("\n📈 Key Statistics:")
    print(f"   Total names: {len(df)}")
    print(f"   Male names: {len(df[df['gender']=='M'])} ({len(df[df['gender']=='M'])/len(df)*100:.1f}%)")
    print(f"   Female names: {len(df[df['gender']=='F'])} ({len(df[df['gender']=='F'])/len(df)*100:.1f}%)")
    print(f"\n   Avg name length — Male: {df[df['gender']=='M']['name_len'].mean():.1f}, Female: {df[df['gender']=='F']['name_len'].mean():.1f}")
    print(f"   Avg vowel ratio — Male: {df[df['gender']=='M']['vowel_ratio'].mean():.3f}, Female: {df[df['gender']=='F']['vowel_ratio'].mean():.3f}")
    print(f"   Ends with vowel — Male: {df[df['gender']=='M']['ends_vowel'].mean()*100:.1f}%, Female: {df[df['gender']=='F']['ends_vowel'].mean()*100:.1f}%")
    print(f"\n   📁 Plots saved to: {OUTPUT_DIR}/")

    return df


# ============================================================
# STEP 3: FEATURE ENGINEERING
# ============================================================
def extract_features(name):
    """Extract hand-crafted features from a name."""
    name_lower = name.lower().strip()

    features = {}

    # Length features
    features["length"] = len(name_lower)
    features["log_length"] = np.log1p(len(name_lower))

    # Last N characters (strong signal for Indian names)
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

    # Ending patterns (key for Indian names)
    features["ends_with_a"] = 1 if name_lower.endswith("a") else 0
    features["ends_with_i"] = 1 if name_lower.endswith("i") else 0
    features["ends_with_e"] = 1 if name_lower.endswith("e") else 0
    features["ends_with_vowel"] = 1 if name_lower[-1] in "aeiou" else 0
    features["ends_with_n"] = 1 if name_lower.endswith("n") else 0
    features["ends_with_m"] = 1 if name_lower.endswith("m") else 0
    features["ends_with_sh"] = 1 if name_lower.endswith("sh") else 0
    features["ends_with_th"] = 1 if name_lower.endswith("th") else 0
    features["ends_with_ti"] = 1 if name_lower.endswith("ti") else 0
    features["ends_with_ni"] = 1 if name_lower.endswith("ni") else 0
    features["ends_with_ta"] = 1 if name_lower.endswith("ta") else 0
    features["ends_with_ya"] = 1 if name_lower.endswith("ya") else 0
    features["ends_with_ka"] = 1 if name_lower.endswith("ka") else 0
    features["ends_with_na"] = 1 if name_lower.endswith("na") else 0
    features["ends_with_la"] = 1 if name_lower.endswith("la") else 0
    features["ends_with_ra"] = 1 if name_lower.endswith("ra") else 0
    features["ends_with_ita"] = 1 if name_lower.endswith("ita") else 0
    features["ends_with_ini"] = 1 if name_lower.endswith("ini") else 0
    features["ends_with_ika"] = 1 if name_lower.endswith("ika") else 0

    # Starting patterns
    features["starts_with_sh"] = 1 if name_lower.startswith("sh") else 0
    features["starts_with_pr"] = 1 if name_lower.startswith("pr") else 0
    features["starts_with_su"] = 1 if name_lower.startswith("su") else 0
    features["starts_with_ra"] = 1 if name_lower.startswith("ra") else 0

    # Character presence
    for c in "aeiou":
        features[f"has_{c}"] = 1 if c in name_lower else 0

    return features


def engineer_features(df):
    """Apply feature engineering to the dataset."""
    print("\n" + "="*60)
    print("⚙️  STEP 3: Feature Engineering")
    print("="*60)

    # Extract hand-crafted features
    feature_dicts = df["name"].apply(extract_features).tolist()
    features_df = pd.DataFrame(feature_dicts)

    print(f"✅ Extracted {features_df.shape[1]} features from {len(df)} names")
    print(f"   Feature categories: length, suffixes, prefixes, vowel patterns, char presence")

    return features_df


# ============================================================
# STEP 4: MODEL TRAINING
# ============================================================
def train_models(features_df, labels):
    """Train and compare multiple models."""
    print("\n" + "="*60)
    print("🧠 STEP 4: Model Training & Comparison")
    print("="*60)

    # Encode labels
    le = LabelEncoder()
    y = le.fit_transform(labels)  # F=0, M=1

    # Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        features_df, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )

    print(f"\n📊 Split: Train={len(X_train)}, Test={len(X_test)}")

    # Define models
    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=200, max_depth=5, learning_rate=0.1, random_state=RANDOM_STATE
        ),
    }

    results = {}
    trained_models = {}

    print("\n" + "-"*55)
    print(f"{'Model':<25} {'Accuracy':>10} {'F1 Score':>10} {'CV Mean':>10}")
    print("-"*55)

    for name, model in models.items():
        # Train
        model.fit(X_train, y_train)
        trained_models[name] = model

        # Predict
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

        # Metrics
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred, average="weighted")

        # Cross-validation
        cv_scores = cross_val_score(model, features_df, y, cv=5, scoring="accuracy")
        cv_mean = cv_scores.mean()

        results[name] = {
            "accuracy": acc,
            "f1": f1,
            "cv_mean": cv_mean,
            "cv_std": cv_scores.std(),
            "y_pred": y_pred,
            "y_proba": y_proba,
        }

        print(f"{name:<25} {acc:>10.4f} {f1:>10.4f} {cv_mean:>10.4f}")

    print("-"*55)

    # Find best model
    best_name = max(results, key=lambda k: results[k]["cv_mean"])
    best_model = trained_models[best_name]
    print(f"\n🏆 Best Model: {best_name} (CV Accuracy: {results[best_name]['cv_mean']:.4f})")

    return trained_models, results, best_name, best_model, le, X_test, y_test


# ============================================================
# STEP 5: EVALUATION & VISUALIZATION
# ============================================================
def evaluate_models(trained_models, results, best_name, le, X_test, y_test):
    """Generate evaluation plots and reports."""
    print("\n" + "="*60)
    print("📈 STEP 5: Model Evaluation")
    print("="*60)

    # 1. Model Comparison Bar Chart
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    model_names = list(results.keys())
    accuracies = [results[m]["accuracy"] for m in model_names]
    f1_scores = [results[m]["f1"] for m in model_names]
    cv_means = [results[m]["cv_mean"] for m in model_names]

    colors = ["#3498db", "#2ecc71", "#e74c3c", "#9b59b6"]

    # Accuracy comparison
    bars = axes[0].bar(model_names, accuracies, color=colors, edgecolor="black")
    axes[0].set_title("Test Accuracy", fontweight="bold", fontsize=14)
    axes[0].set_ylim(0.5, 1.0)
    axes[0].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, accuracies):
        axes[0].text(bar.get_x() + bar.get_width()/2, val + 0.005, f"{val:.3f}",
                     ha="center", fontweight="bold", fontsize=10)

    # F1 Score comparison
    bars = axes[1].bar(model_names, f1_scores, color=colors, edgecolor="black")
    axes[1].set_title("Weighted F1 Score", fontweight="bold", fontsize=14)
    axes[1].set_ylim(0.5, 1.0)
    axes[1].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, f1_scores):
        axes[1].text(bar.get_x() + bar.get_width()/2, val + 0.005, f"{val:.3f}",
                     ha="center", fontweight="bold", fontsize=10)

    # CV Score comparison
    bars = axes[2].bar(model_names, cv_means, color=colors, edgecolor="black")
    axes[2].set_title("5-Fold CV Accuracy", fontweight="bold", fontsize=14)
    axes[2].set_ylim(0.5, 1.0)
    axes[2].tick_params(axis="x", rotation=20)
    for bar, val in zip(bars, cv_means):
        axes[2].text(bar.get_x() + bar.get_width()/2, val + 0.005, f"{val:.3f}",
                     ha="center", fontweight="bold", fontsize=10)

    plt.suptitle("Model Comparison", fontweight="bold", fontsize=16, y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 2. Confusion Matrix for best model
    fig, ax = plt.subplots(figsize=(8, 6))
    cm = confusion_matrix(y_test, results[best_name]["y_pred"])
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                xticklabels=le.classes_, yticklabels=le.classes_,
                annot_kws={"size": 16})
    ax.set_title(f"Confusion Matrix — {best_name}", fontweight="bold", fontsize=14)
    ax.set_xlabel("Predicted", fontsize=12)
    ax.set_ylabel("Actual", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "confusion_matrix.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 3. ROC Curve (for models with predict_proba)
    fig, ax = plt.subplots(figsize=(8, 6))
    for i, (name, res) in enumerate(results.items()):
        if res["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            auc = roc_auc_score(y_test, res["y_proba"])
            ax.plot(fpr, tpr, color=colors[i], linewidth=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, alpha=0.5)
    ax.set_title("ROC Curves", fontweight="bold", fontsize=14)
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.legend(fontsize=10)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "roc_curves.png"), dpi=150, bbox_inches="tight")
    plt.close()

    # 4. Detailed classification report for best model
    print(f"\n📋 Classification Report — {best_name}:")
    print(classification_report(y_test, results[best_name]["y_pred"],
                                target_names=le.classes_))

    # 5. Feature importance (if available)
    best_model = trained_models[best_name]
    if hasattr(best_model, "feature_importances_"):
        fig, ax = plt.subplots(figsize=(12, 8))
        feat_imp = pd.Series(best_model.feature_importances_,
                             index=X_test.columns).nlargest(25)
        feat_imp.plot(kind="barh", ax=ax, color="#3498db", edgecolor="black")
        ax.set_title(f"Top 25 Features — {best_name}", fontweight="bold", fontsize=14)
        ax.set_xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150, bbox_inches="tight")
        plt.close()
        print(f"\n🔍 Top 10 Features:")
        for feat, imp in feat_imp.head(10).items():
            print(f"   {feat}: {imp:.4f}")

    print(f"\n📁 All plots saved to: {OUTPUT_DIR}/")


# ============================================================
# STEP 6: PREDICTION & DEMO
# ============================================================
def predict_gender(name, model, le):
    """Predict gender for a single name."""
    features = extract_features(name)
    features_df = pd.DataFrame([features])
    pred = model.predict(features_df)[0]
    proba = model.predict_proba(features_df)[0]
    gender = le.inverse_transform([pred])[0]
    confidence = max(proba) * 100
    return gender, confidence


def demo_predictions(model, le):
    """Run predictions on test names."""
    print("\n" + "="*60)
    print("🔮 STEP 6: Gender Predictions Demo")
    print("="*60)

    test_names = {
        "Known Male": ["Rahul", "Amit", "Suresh", "Rajesh", "Vikram", "Arjun",
                        "Karthik", "Rohit", "Aditya", "Sanjay"],
        "Known Female": ["Priya", "Anita", "Sunita", "Kavita", "Neha", "Pooja",
                          "Shruti", "Divya", "Meena", "Deepika"],
        "Ambiguous": ["Kiran", "Suman", "Harpreet", "Navjot", "Daksh", "Simran"],
        "Unseen Names": ["Vihaan", "Aarohi", "Reyansh", "Myra", "Kiaan", "Anvi",
                          "Dhruvi", "Parth", "Ishaan", "Tara"],
    }

    for category, names in test_names.items():
        print(f"\n{'─'*45}")
        print(f"  {category}")
        print(f"{'─'*45}")
        for name in names:
            gender, confidence = predict_gender(name, model, le)
            gender_label = "♂ Male" if gender == "M" else "♀ Female"
            bar = "█" * int(confidence / 5) + "░" * (20 - int(confidence / 5))
            print(f"  {name:<15} → {gender_label:<12} [{bar}] {confidence:.1f}%")


def save_model(model, le):
    """Save the trained model and label encoder."""
    model_path = os.path.join(MODEL_DIR, "gender_model.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

    with open(model_path, "wb") as f:
        pickle.dump(model, f)
    with open(le_path, "wb") as f:
        pickle.dump(le, f)

    print(f"\n💾 Model saved to: {model_path}")
    print(f"   Label encoder saved to: {le_path}")


# ============================================================
# MAIN
# ============================================================
def main():
    print("╔" + "═"*58 + "╗")
    print("║   GENDER PREDICTION MODEL FROM INDIAN NAMES              ║")
    print("║   ML Pipeline — End to End                               ║")
    print("╚" + "═"*58 + "╝")

    # Step 1: Create dataset
    df = create_dataset()

    # Step 2: EDA
    df = run_eda(df)

    # Step 3: Feature engineering
    features_df = engineer_features(df)

    # Step 4: Train models
    trained_models, results, best_name, best_model, le, X_test, y_test = \
        train_models(features_df, df["gender"])

    # Step 5: Evaluate
    evaluate_models(trained_models, results, best_name, le, X_test, y_test)

    # Step 6: Demo predictions
    demo_predictions(best_model, le)

    # Save best model
    save_model(best_model, le)

    print("\n" + "="*60)
    print("✅ PIPELINE COMPLETE!")
    print("="*60)
    print(f"\n📁 Outputs:")
    print(f"   Data:   {DATA_DIR}/indian_names.csv")
    print(f"   Plots:  {OUTPUT_DIR}/")
    print(f"   Model:  {MODEL_DIR}/gender_model.pkl")
    print(f"\n🚀 To predict a name, use:")
    print(f'   python3 -c "from gender_model import *; m,le=load_model(); print(predict_gender(\'YourName\', m, le))"')


def load_model():
    """Load saved model and label encoder."""
    model_path = os.path.join(MODEL_DIR, "gender_model.pkl")
    le_path = os.path.join(MODEL_DIR, "label_encoder.pkl")
    with open(model_path, "rb") as f:
        model = pickle.load(f)
    with open(le_path, "rb") as f:
        le = pickle.load(f)
    return model, le


if __name__ == "__main__":
    main()
