import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

data = pd.read_csv("D:\\BIT\\time\\spam.csv")
st.title("📧 Email Spam Detection - ML Model Comparison")
st.write("📦 Original Dataset Shape:", data.shape)

data.drop_duplicates(inplace=True)
st.write("🧹 After Removing Duplicates:", data.shape)

data['Category']=data['Category'].replace(['ham','spam'],['Not spam','Spam'])

# Pie Chart: Spam vs Not Spam
st.subheader("📊 Spam vs Not Spam Distribution")
category_counts = data['Category'].value_counts()
fig1,ax1=plt.subplots()
ax1.pie(category_counts,labels=category_counts.index,autopct='%1.1f%%',startangle=90,colors=["skyblue", "lightcoral"])
ax1.axis('equal')
st.pyplot(fig1)

# Feature Preparation
mess=data['Message']
cat=data['Category']

mess_train,mess_test,cat_train,cat_test=train_test_split(mess,cat,test_size=0.2,random_state=42)

cv=CountVectorizer(stop_words='english')
features_train=cv.fit_transform(mess_train)
features_test=cv.transform(mess_test)

# Model Selection Dropdown
st.sidebar.title("⚙️ Select Model")
model_option=st.sidebar.selectbox("Choose an Algorithm:",("Naive Bayes","Logistic Regression","SVM","Random Forest"))

# Model Training
if model_option=="Naive Bayes":
    model = MultinomialNB()
elif model_option=="Logistic Regression":
    model=LogisticRegression()
elif model_option=="SVM":
    model=LinearSVC()
elif model_option=="Random Forest":
    model=RandomForestClassifier(n_estimators=100, random_state=42)

model.fit(features_train, cat_train)

# Prediction Function
def predict(message):
    input_data=cv.transform([message])
    return model.predict(input_data)[0]

# User Input Interface
st.subheader(f"💬 Test a Message using {model_option}")
input_mess=st.text_input("Enter a message to validate:")
if st.button("Predict"):
    result=predict(input_mess)
    if result=="Spam":
        st.error("🚨 This message is **SPAM**")
    else:
        st.success("✅ This message is **Not Spam**")

# Model Evaluation
st.subheader(f"📈 Model Evaluation: {model_option}")
y_pred=model.predict(features_test)
accuracy=accuracy_score(cat_test, y_pred)
st.write(f"✅ **Accuracy:** {accuracy:.4f}")

cm=confusion_matrix(cat_test, y_pred)
st.write("🔍 **Confusion Matrix:**")
fig2,ax2=plt.subplots()
sns.heatmap(cm,annot=True,fmt='d',cmap='Blues',xticklabels=["Not spam", "Spam"],yticklabels=["Not spam", "Spam"])
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig2)

st.write("📄 **Classification Report:**")
st.text(classification_report(cat_test, y_pred))
