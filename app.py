from flask import Flask, request, Response
import assistant

app = Flask(__name__)


@app.route("/ask", methods=["POST"])
def ask_question():
    question = request.get_data(as_text=True).strip()

    if not question:
        return "Missing question", 400

    print(f"ESP32 > {question}")

    try:
        answer = assistant.ask(question)["answer"]
    except Exception as e:
        print(f"ERROR handling question: {e}")
        answer = "Sorry, something went wrong answering that — try again."

    print(f"AI > {answer}")

    return Response(answer, mimetype="text/plain")


@app.route("/status", methods=["GET"])
def status():
    return "online"


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)