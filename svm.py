import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Load and preprocess the data
data = pd.read_csv("D:\\BIT\\time\\spam.csv")
data.drop_duplicates(inplace=True)
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not spam', 'spam'])

# Split data
mess = data['Message']
cat = data['Category']
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2, random_state=42)

# Convert text to numeric
cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)
features_test = cv.transform(mess_test)

# Train SVM model
model = LinearSVC()
model.fit(features_train, cat_train)

# Predict function
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

# Streamlit interface
st.title('📩 E-mail Spam Detection using Support Vector Machine (SVM)')

input_mess = st.text_input('Enter a message to validate:')
if st.button('Validate'):
    output = predict(input_mess)
    prediction = output[0]
    if prediction == "spam":
        st.error("🚨 This message is **SPAM**")
    else:
        st.success("✅ This message is **Not Spam**")

# ---------------------------
# 📈 Model Testing & Evaluation
# ---------------------------
st.subheader("📈 Model Evaluation")

# Accuracy Score
y_pred = model.predict(features_test)
accuracy = accuracy_score(cat_test, y_pred)
st.write(f"✅ **Model Accuracy:** {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(cat_test, y_pred)
st.write("🔍 **Confusion Matrix:**")
fig, ax = plt.subplots()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Not spam", "Spam"], yticklabels=["Not spam", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig)

# Classification Report
st.write("📄 **Classification Report:**")
st.text(classification_report(cat_test, y_pred))
