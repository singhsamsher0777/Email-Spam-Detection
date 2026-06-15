import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

# Load data
data = pd.read_csv("D:\\BIT\\time\\spam.csv")
st.write("📦 Original Dataset Shape:", data.shape)

# Drop duplicates
data.drop_duplicates(inplace=True)
st.write("🧹 After Removing Duplicates:", data.shape)

# Rename categories
data['Category'] = data['Category'].replace(['ham', 'spam'], ['Not spam', 'Spam'])

# Pie chart visualization
st.subheader("📊 Spam vs Not Spam Distribution")
category_counts = data['Category'].value_counts()
fig, ax = plt.subplots()
ax.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%', startangle=90, colors=["skyblue", "lightcoral"])
ax.axis('equal')
st.pyplot(fig)

# Split dataset
mess = data['Message']
cat = data['Category']
mess_train, mess_test, cat_train, cat_test = train_test_split(mess, cat, test_size=0.2)

# Convert text to numeric
cv = CountVectorizer(stop_words='english')
features_train = cv.fit_transform(mess_train)
features_test = cv.transform(mess_test)

# Use Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(features_train, cat_train)

# Predict function
def predict(message):
    input_message = cv.transform([message]).toarray()
    result = model.predict(input_message)
    return result

# Streamlit Interface
st.title('📧 Email Spam Detection using Random Forest')

input_mess = st.text_input('Enter a message to validate:')
if st.button('Predict'):
    output = predict(input_mess)
    prediction = output[0]
    if prediction == "Spam":
        st.error("🚨 This message is **SPAM**")
    else:
        st.success("✅ This message is **Not Spam**")

# ---------------------------
# 📈 Testing & Evaluation
# ---------------------------
st.subheader("📈 Model Evaluation")

# Accuracy
y_pred = model.predict(features_test)
accuracy = accuracy_score(cat_test, y_pred)
st.write(f"✅ **Model Accuracy:** {accuracy:.4f}")

# Confusion Matrix
cm = confusion_matrix(cat_test, y_pred)
st.write("🔍 **Confusion Matrix:**")
fig2, ax2 = plt.subplots()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=["Not spam", "Spam"], yticklabels=["Not spam", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig2)

# Classification Report
st.write("📄 **Classification Report:**")
st.text(classification_report(cat_test, y_pred))
