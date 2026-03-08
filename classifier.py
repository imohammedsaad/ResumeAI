import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

TRAINING_DATA = {
    "texts": [
        # Data Science resumes
        "experienced in python pandas numpy machine learning data analysis statistical modeling tensorflow deep learning neural networks data visualization matplotlib seaborn jupyter notebook",
        "data scientist with expertise in predictive modeling regression classification clustering nlp natural language processing scikit-learn keras pytorch big data analytics",
        "skilled in data mining feature engineering model evaluation cross validation hyperparameter tuning random forest gradient boosting xgboost data pipeline etl",
        "machine learning engineer experienced in deep learning computer vision image classification object detection convolutional neural networks recurrent neural networks transformers",
        "data analyst proficient in sql python r tableau powerbi statistical analysis ab testing hypothesis testing exploratory data analysis data warehousing",

        # Web Development resumes
        "full stack developer experienced in react nodejs express mongodb html css javascript typescript restful api web development responsive design",
        "frontend developer skilled in angular vue react bootstrap sass webpack spa single page application ui ux design figma adobe xd",
        "backend developer with expertise in django flask python postgresql redis docker api development microservices architecture server deployment nginx",
        "web developer proficient in html5 css3 javascript jquery php mysql wordpress drupal web hosting domain management seo optimization",
        "mern stack developer experienced in mongodb express react nodejs graphql socket authentication jwt oauth deployment heroku aws",

        # Mobile Development resumes
        "android developer experienced in kotlin java android studio firebase material design xml layouts recyclerview retrofit room database jetpack compose",
        "ios developer skilled in swift xcode uikit swiftui core data alamofire cocoapods interface builder auto layout push notifications",
        "mobile app developer with experience in react native flutter dart cross platform development firebase google maps api push notifications app store deployment",
        "mobile developer proficient in java kotlin swift objective-c rest api integration sqlite realm database mobile ui design app testing",

        # DevOps / Cloud resumes
        "devops engineer experienced in aws azure docker kubernetes jenkins terraform ansible ci cd pipeline infrastructure automation monitoring grafana prometheus",
        "cloud engineer skilled in aws ec2 s3 lambda rds cloudformation azure devops gcp google cloud platform serverless architecture load balancing",
        "site reliability engineer with expertise in linux bash scripting docker containers kubernetes orchestration monitoring alerting incident response automation ansible puppet chef",
        "systems administrator proficient in linux windows server networking tcp ip dns dhcp active directory group policy virtualization vmware disaster recovery",

        # Cybersecurity resumes
        "cybersecurity analyst experienced in network security penetration testing vulnerability assessment siem splunk firewall ids ips incident response threat analysis malware analysis",
        "security engineer skilled in ethical hacking kali linux burp suite nmap wireshark owasp security auditing compliance gdpr iso 27001 risk assessment",

        # Business Analyst / Management resumes
        "business analyst experienced in requirements gathering stakeholder management agile scrum jira confluence data analysis sql excel powerpoint project planning documentation",
        "project manager skilled in agile methodology scrum master pmp certification risk management budget planning resource allocation team leadership sprint planning retrospective",
        "product manager with expertise in product strategy roadmap planning market research user research competitive analysis kpi metrics okr stakeholder communication prioritization",
    ],
    "labels": [
        "Data Science", "Data Science", "Data Science", "Data Science", "Data Science",
        "Web Development", "Web Development", "Web Development", "Web Development", "Web Development",
        "Mobile Development", "Mobile Development", "Mobile Development", "Mobile Development",
        "DevOps / Cloud", "DevOps / Cloud", "DevOps / Cloud", "DevOps / Cloud",
        "Cybersecurity", "Cybersecurity",
        "Business / Management", "Business / Management", "Business / Management"
    ]
}

MODEL_PATH = "model.pkl"


def build_pipeline():
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            max_features=500,
            stop_words='english',
            ngram_range=(1, 2)  # Use unigrams and bigrams
        )),
        ('classifier', MultinomialNB(alpha=1.0))
    ])
    return pipeline


def train_model():
    pipeline = build_pipeline()
    pipeline.fit(TRAINING_DATA["texts"], TRAINING_DATA["labels"])

    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(pipeline, f)

    print("Model trained and saved successfully!")
    return pipeline


def load_model():
    if os.path.exists(MODEL_PATH):
        with open(MODEL_PATH, 'rb') as f:
            return pickle.load(f)
    else:
        return train_model()


def predict_job_role(text):

    model = load_model()

    # Predict category
    prediction = model.predict([text])[0]

    # Get probability scores
    probabilities = model.predict_proba([text])[0]
    categories = model.classes_

    # sorted list of (category, probability)
    scores = []
    for cat, prob in zip(categories, probabilities):
        scores.append({
            "category": cat,
            "score": round(prob * 100, 1)
        })

    # Sort by score descending
    scores.sort(key=lambda x: x["score"], reverse=True)

    return {
        "predicted_role": prediction,
        "confidence": scores[0]["score"],
        "all_scores": scores
    }


if __name__ == "__main__":
    train_model()
    print("\nTesting with a sample resume...")
    sample = "python developer with experience in django flask rest api postgresql docker git linux"
    result = predict_job_role(sample)
    print(f"Predicted Role: {result['predicted_role']}")
    print(f"Confidence: {result['confidence']}%")
