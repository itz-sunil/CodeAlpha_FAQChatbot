
import streamlit as st
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="FAQ Chatbot",
    page_icon="💬"
)

st.title("FAQ Chatbot")
st.write("Ask me questions about Artificial Intelligence!")

# FAQ dataset
faqs = {
    "What is Artificial Intelligence?":
        "Artificial Intelligence (AI) is the ability of machines to perform tasks that normally require human intelligence.",

    "What is Machine Learning?":
        "Machine Learning is a branch of AI that allows computers to learn from data and improve their performance.",

    "What is Deep Learning?":
        "Deep Learning is a subset of Machine Learning that uses neural networks with multiple layers.",

    "What is Python?":
        "Python is a popular programming language used in AI, Data Science, web development, and automation.",

    "What is Data Science?":
        "Data Science is the process of collecting, analyzing, and interpreting data to gain useful insights.",

    "What is NLP?":
        "Natural Language Processing (NLP) helps computers understand, interpret, and process human language.",

    "What is Generative AI?":
        "Generative AI is a type of artificial intelligence that creates new content such as text, images, and code.",

    "What is a chatbot?":
        "A chatbot is a computer program that interacts with users and answers their questions automatically."
}

# Text preprocessing
def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
    return text

questions = list(faqs.keys())
processed_questions = [preprocess(q) for q in questions]

# Convert questions into TF-IDF vectors
vectorizer = TfidfVectorizer()
faq_vectors = vectorizer.fit_transform(processed_questions)

# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

user_question = st.chat_input("Ask your question here...")

if user_question:
    st.session_state.messages.append({
        "role": "user",
        "content": user_question
    })

    with st.chat_message("user"):
        st.write(user_question)

    processed_input = preprocess(user_question)
    input_vector = vectorizer.transform([processed_input])

    similarities = cosine_similarity(input_vector, faq_vectors)
    best_match = similarities.argmax()
    confidence = similarities[0][best_match]

    if confidence >= 0.15:
        answer = faqs[questions[best_match]]
    else:
        answer = "Sorry, I couldn't find a suitable answer. Please try another question."

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })

    with st.chat_message("assistant"):
        st.write(answer)
