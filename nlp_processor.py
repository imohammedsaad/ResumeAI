import nltk
import re
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords

# NLTK data
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Predefined skills
SKILL_DATABASE = {
    "Programming Languages": [
        "python", "java", "javascript", "c++", "c#", "ruby", "php",
        "swift", "kotlin", "typescript", "golang", "rust", "scala",
        "html", "css", "sql", "r", "matlab", "perl"
    ],
    "Web Development": [
        "react", "angular", "vue", "node", "express", "django", "flask",
        "spring", "bootstrap", "jquery", "rest", "api", "graphql",
        "html5", "css3", "sass", "webpack", "nextjs", "mongodb"
    ],
    "Data Science": [
        "pandas", "numpy", "matplotlib", "seaborn", "scikit-learn",
        "tensorflow", "keras", "pytorch", "tableau", "powerbi",
        "statistics", "regression", "classification", "clustering",
        "nlp", "computer vision", "deep learning", "machine learning"
    ],
    "Cloud & DevOps": [
        "aws", "azure", "gcp", "docker", "kubernetes", "jenkins",
        "terraform", "ansible", "ci/cd", "linux", "git", "github",
        "gitlab", "nginx", "apache"
    ],
    "Database": [
        "mysql", "postgresql", "mongodb", "redis", "oracle",
        "sqlite", "cassandra", "firebase", "dynamodb", "elasticsearch"
    ],
    "Soft Skills": [
        "leadership", "communication", "teamwork", "problem solving",
        "analytical", "management", "agile", "scrum", "collaboration"
    ]
}


def tokenize_text(text):
    tokens = word_tokenize(text.lower())
    stop_words = set(stopwords.words('english'))
    filtered = [t for t in tokens if t.isalpha() and t not in stop_words]
    return filtered


def extract_skills(text):
    text_lower = text.lower()
    found_skills = {}

    for category, skills in SKILL_DATABASE.items():
        matched = []
        for skill in skills:
            # word boundary matching for short skills
            if len(skill) <= 2:
                pattern = r'\b' + re.escape(skill) + r'\b'
                if re.search(pattern, text_lower):
                    matched.append(skill.upper())
            else:
                if skill in text_lower:
                    matched.append(skill.title())
        if matched:
            found_skills[category] = matched

    return found_skills


def get_skill_summary(skills_dict):
    all_skills = []
    for category, skills in skills_dict.items():
        all_skills.extend(skills)
    return all_skills


def get_word_count(text):
    tokens = tokenize_text(text)
    return {
        "total_words": len(text.split()),
        "meaningful_words": len(tokens),
        "unique_words": len(set(tokens))
    }
