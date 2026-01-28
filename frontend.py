import pandas as pd
import numpy as np
import streamlit as st
import joblib
import re

# defining clean text function
def clean(text):
    text = text.lower() # convert to lowercase
    text = re.sub(r'\s+', ' ', text).strip() # remove extra spaces
    text = re.sub(r'\[.*?\]', '', text) # remove anything within brackets
    text = re.sub(r'\\W', ' ', text) # replacing non word characters with space
    text = re.sub('<.*?>+', '', text) # remove HTML tags
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE) # remove URLs
    text = re.sub(r'[%s]' % re.escape("""!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~"""), '', text) # removed punctuation
    text = re.sub(r'\n', '', text) # remove new line characters
    text = re.sub(r'\w*\d\w*', '', text) # remove words containing numbers
    return text

# Load the trained model and vectorizer
model = joblib.load('fake_news_model.jb')
vectorizer = joblib.load('vectorizer.jb')

# Set up the Streamlit app

st.set_page_config(page_title="Fake News Detection", page_icon="📰", layout="centered", initial_sidebar_state="auto")

st.title("Fake News Detection")

st.write("Enter the news article text below to check if it's Fake or Real.")

# Input text area
user_input = st.text_area("News Article Text", height=200)

if st.button("Predict"):
    if user_input.strip() == "":
        st.write("Please enter some text to analyze.")
    else:
        # Clean the input text
        cleaned_input = clean(user_input)
        
        # Transform the input text using the loaded vectorizer
        input_vector = vectorizer.transform([cleaned_input])
        
        # Make prediction using the loaded model
        prediction = model.predict(input_vector)
        
        # Display the result
        if prediction[0] == 0:
            st.error("The news article is likely: FAKE")
        else:
            st.success("The news article is likely: REAL")