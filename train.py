import json
import pickle
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

with open("intents.json") as f:
    data = json.load(f)

questions=[]
labels=[]

for intent in data["intents"]:
    for pattern in intent["patterns"]:
        questions.append(pattern)
        labels.append(intent["tag"])

vectorizer=CountVectorizer()
X=vectorizer.fit_transform(questions)

model=MultinomialNB()
model.fit(X,labels)

pickle.dump(model,open("model.pkl","wb"))
pickle.dump(vectorizer,open("vectorizer.pkl","wb"))

print("Model Trained Successfully")