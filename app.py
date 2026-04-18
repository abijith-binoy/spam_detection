import joblib
import streamlit as st
import joblib 

#load model
model = joblib.load('spam_model.pkl')
vec = joblib.load('vectorizer.pkl')
st.title('Spam Message Detector')
st.write("Enter an SMS message to see if it's spam or not.")

user_input = st.text_area('Message',placeholder='Type your message here...')

if st.button('predict'):
    if user_input:
        new = vec.transform([user_input])
        predict = model.predict(new)[0]
    if predict == 1:
                st.error(" This message looks like **SPAM**!")
    else:
                st.success(" This message looks like **HAM** (Not Spam).")
else:
            st.warning("Please enter a message to predict.")