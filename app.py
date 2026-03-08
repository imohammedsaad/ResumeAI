import os
import nltk
from flask import Flask, render_template, request, redirect, flash
from resume_parser import parse_resume
from nlp_processor import extract_skills, get_skill_summary, get_word_count
from classifier import predict_job_role, train_model

# Download NLTK data (needed for production servers)
nltk.download('punkt', quiet=True)
nltk.download('stopwords', quiet=True)
nltk.download('punkt_tab', quiet=True)

# Train the ML model on startup
print("Training ML model...")
train_model()
print("Model ready!")

app = Flask(__name__)
app.secret_key = "resume-analyzer-secret-key"

# Upload folder
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 5 * 1024 * 1024


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() == 'pdf'


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/analyze', methods=['POST'])
def analyze():
    if 'resume' not in request.files:
        flash('No file uploaded. Please select a PDF file.')
        return redirect('/')

    file = request.files['resume']

    if file.filename == '':
        flash('No file selected. Please choose a PDF file.')
        return redirect('/')

    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a PDF file only.')
        return redirect('/')

    try:
        # 1: Parsing the resume
        parsed_data = parse_resume(file)
        if not parsed_data['cleaned_text']:
            flash('Could not extract text from the PDF. Please try another file.')
            return redirect('/')

        # 2: Extract skills using NLP (from nlp_processor.py)
        skills = extract_skills(parsed_data['cleaned_text'])
        all_skills = get_skill_summary(skills)
        word_stats = get_word_count(parsed_data['cleaned_text'])

        # 3: Classify resume into a job role
        classification = predict_job_role(parsed_data['cleaned_text'])

        # 4: Prepare results
        results = {
            "name": parsed_data['name'],
            "email": parsed_data['email'],
            "phone": parsed_data['phone'],
            "skills": skills,
            "all_skills": all_skills,
            "skill_count": len(all_skills),
            "word_stats": word_stats,
            "classification": classification,
            "filename": file.filename
        }

        return render_template('results.html', results=results)

    except Exception as e:
        flash(f'Error analyzing resume: {str(e)}')
        return redirect('/')


@app.route('/about')
def about():
    return render_template('about.html')


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(debug=True, host='0.0.0.0', port=port)
