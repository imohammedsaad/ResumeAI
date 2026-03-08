import PyPDF2
import re


def extract_text_from_pdf(pdf_file):
    reader = PyPDF2.PdfReader(pdf_file)
    text = ""
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"
    return text.strip()


def clean_text(text):
    text = re.sub(r'\s+', ' ', text)
    text = re.sub(r'[^\w\s.,;:\-@/()]+', '', text)
    return text.strip()


def extract_email(text):
    pattern = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'
    match = re.search(pattern, text)
    return match.group(0) if match else "Not found"


def extract_phone(text):
    pattern = r'[\+]?[\d\s\-().]{10,15}'
    match = re.search(pattern, text)
    return match.group(0).strip() if match else "Not found"


def extract_name(text):
    lines = text.strip().split('\n')
    if lines:
        for line in lines:
            line = line.strip()
            if len(line) > 1 and len(line) < 50:
                name = re.sub(r'[0-9]', '', line).strip()
                if name:
                    return name
    return "Not found"


def parse_resume(pdf_file):
    raw_text = extract_text_from_pdf(pdf_file)
    cleaned = clean_text(raw_text)

    return {
        "raw_text": raw_text,
        "cleaned_text": cleaned,
        "email": extract_email(raw_text),
        "phone": extract_phone(raw_text),
        "name": extract_name(raw_text)
    }
