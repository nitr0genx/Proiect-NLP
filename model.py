import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report


train_df = pd.read_csv('data/processed/train.csv')
test_df = pd.read_csv('data/processed/test.csv')

X_train = train_df['text']
y_train = train_df['label']

X_test = test_df['text']
y_test = test_df['label']



model = Pipeline([
    ('vectorizer', TfidfVectorizer(analyzer='char', ngram_range=(3, 3))),
    ('classifier', LinearSVC(dual='auto'))
])


model.fit(X_train, y_train)


y_pred = model.predict(X_test)
print("\nModel Performance:")
print(classification_report(y_test, y_pred))


while True:
    sample_text = [input('Introduceti textul: ')]
    prediction = model.predict(sample_text)
    print(f"Test Prediction: {prediction[0]}\n")