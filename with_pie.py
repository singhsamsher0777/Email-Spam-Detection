import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
import streamlit as st
import matplotlib.pyplot as plt  # Fixed import

# Load data
data = pd.read_csv("D:\\BIT\\time\\spam.csv")
st.write("Original Dataset Shape:", data.shape)

# Drop duplicates
data.drop_duplicates(inplace=True)


st.write("After Removing Duplicates:", data.shape)

# Label Normalization
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not spam', 'Spam'])

#stopword removal
cv = CountVectorizer(stop_words='english')


# Pie chart
st.subheader("📊 Spam vs Not Spam Distribution")
category_counts = data['Category'].value_counts()
fig, ax = plt.subplots()
ax.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=90, colors=["skyblue", "lightcoral"])
ax.axis('equal')
st.pyplot(fig)

# Split data
mess = data['Message']
cat = data['Category']
(mess_train, mess_test, cat_train, cat_test) = train_test_split(mess, cat, test_size=0.2)

# Vectorization
cv = CountVectorizer(stop_words='english')
features = cv.fit_transform(mess_train)

# Model
model = MultinomialNB()
model.fit(features, cat_train)

# Prediction function
def predict(meassage):
    input_message = cv.transform([meassage]).toarray()
    result = model.predict(input_message)
    return result

# Streamlit Interface
st.title('📧 Email Spam Detection')
input_mess = st.text_input('Enter a message to validate:')
if st.button('Predict'):
    output = predict(input_mess)
    prediction = output[0]
    if prediction == "Spam":
        st.error("🚨 This message is **SPAM**")
    else:
        st.success("✅ This message is **Not Spam**")
