import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB

st.set_page_config(page_title="Spam Detector",page_icon="📩",layout="centered")

st.markdown("<h1 style='text-align: center;'>📩 Spam Message Detector</h1>",unsafe_allow_html=True)
st.markdown("<p style='text-align:center;'>Check whether the message is Spam or Not </p>",unsafe_allow_html=True)

df=pd.read_csv("spam.csv",encoding='latin-1')
df=df[['v1','v2']]
df.columns=['label','message']
df['label']=df['label'].map({'ham':0,'spam':1})

vectorizer=CountVectorizer()
X=vectorizer.fit_transform(df['message'])

model=MultinomialNB()
model.fit(X,df['label'])

user_input=st.text_area("✉️ Enter your message here:",height=150)
if st.button("🔍 check message"):
	if user_input.strip()=="":
	    st.warning("⚠️Please enter a msg first")
	else:
            input_vec=vectorizer.transform([user_input])
            result =model.predict(input_vec)
            prob=model.predict_proba(input_vec)
            confidence=prob[0][result[0]]*100
            st.markdown("---")
            if result[0]==1:
                st.error(f"🚨 Spam Messsage({confidence:.2f}%confidence)")
            else:
                st.success(f"✅Not Spam({confidence:.2f}% confidence)")

