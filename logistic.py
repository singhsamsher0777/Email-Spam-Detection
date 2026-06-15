import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Load and preprocess data
data = pd.read_csv("D:\\BIT\\time\\spam.csv")
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not spam', 'spam'])

mess = data['Message']
cat = data['Category']

# Split data
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2)

# Feature extraction
cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)
features_test = cv.transform(mess_test)

# Use Logistic Regression
model = LogisticRegression()
model.fit(features_train, cat_train)

# Predict function
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

# Streamlit web interface
st.header('📧 E-mail Spam Detection (Logistic Regression)')

input_mess = st.text_input('Enter Message Here:-')
if st.button('Validate'):
    output = predict(input_mess)
    prediction = output[0]
    if prediction == "spam":
        st.error("🚨 This message is **SPAM**")
    else:
        st.success("✅ This message is **Not Spam**")

# ---------------------------
# 📊 Testing & Evaluation
# ---------------------------
st.subheader("📈 Model Evaluation Metrics")

# Model accuracy
y_pred = model.predict(features_test)
accuracy = accuracy_score(cat_test, y_pred)
st.write(f"✅ **Model Accuracy:** {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(cat_test, y_pred)
st.write("🔍 **Confusion Matrix:**")

fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not spam", "Spam"], yticklabels=["Not spam", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.write("📄 **Classification Report:**")
st.text(classification_report(cat_test, y_pred))
