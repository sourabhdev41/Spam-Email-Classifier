# Spam Email Classifier

A beginner-friendly Python project that predicts whether an email message is spam or genuine.

## Features

- Multinomial Naive Bayes machine learning model
- TF-IDF text conversion
- Flask website
- Model training and test report
- Small sample email dataset
- Simple web page for testing messages

## Project folders

```text
spam_email_classifier/
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── LICENSE
├── .gitignore
├── data/
│   └── emails.csv
├── model/
│   └── spam_model.pkl
├── templates/
│   └── index.html
└── static/
    └── style.css
```

## Requirements

- Python 3.10 or newer
- pip

## Run on Mac or Linux

Open a terminal in this project folder and run:

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## Run on Windows

```powershell
py -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python train_model.py
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

## How it works

1. The user enters an email message.
2. TF-IDF changes the words into number values.
3. The Naive Bayes model checks patterns learned from the training examples.
4. The model predicts `Spam` or `Genuine`.
5. The website shows the result and a confidence score.

## Train the model again

If you add more examples to `data/emails.csv`, run:

```bash
python train_model.py
```

The CSV must have two columns named `text` and `label`.

Use:
- `ham` for a genuine message
- `spam` for a spam message

## Upload to GitHub

1. Create a new empty repository on GitHub.
2. Extract this ZIP file.
3. Open the extracted folder.
4. Upload all files and folders to the repository, or use Git:

```bash
git init
git add .
git commit -m "Add spam email classifier project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

Replace the GitHub URL with your own repository URL.

## Dataset note

The included dataset has only 60 sample messages. It is for learning and a basic demonstration. It is too small for a dependable real-world spam filter. Test results can change when you use a different dataset. For better results, train and test with a much larger labelled email dataset.

## Project limits

- The model checks the email text only. It does not check sender details, links, or attachments.
- The confidence score is the model's estimated probability, not a promise that the prediction is correct.
- Do not use this student project as the only protection for a real email account.

## License

This project is shared under the MIT License. See `LICENSE`.
