from flask import Flask,render_template,request
import pickle,json,random

app=Flask(__name__)

model=pickle.load(open("model.pkl","rb"))
vectorizer=pickle.load(open("vectorizer.pkl","rb"))

with open("intents.json") as f:
    intents=json.load(f)

def get_response(msg):

    msg = msg.lower().strip()

    X = vectorizer.transform([msg])

    if X.nnz == 0:
        return "Sorry, I don't understand. Please ask valid questions."

    tag = model.predict(X)[0]

    for intent in intents["intents"]:
        if intent["tag"] == tag:
            return random.choice(intent["responses"])

    return "I don't understand"
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get")
def chatbot():
    msg=request.args.get("msg")
    return get_response(msg)

if __name__=="__main__":
    app.run()