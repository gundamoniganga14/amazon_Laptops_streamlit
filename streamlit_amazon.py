import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

# PAGE CONFIG

st.set_page_config(page_title="Amazon Laptop Price Prediction", layout="wide")

st.title("Amazon Laptop Price Prediction App")


# LOAD DATA

@st.cache_data
def load_data():
    df = pd.read_csv('amazon_laptop_price_dataset.csv')
    return df

df = load_data()

st.subheader("Original Dataset")
st.dataframe(df.head())

# NULL VALUES CHECK

st.subheader("Missing Values Before Processing")
st.write(df.isnull().sum())

# CONVERT USD TO INR

df['price_INR'] = df['Price_USD'] * 90.94
st.write(df['price_INR'])

st.write(df)

# BOXPLOT

st.subheader("Boxplot Before Outlier Removal")
col1, col2, col3 = st.columns([1, 2, 1])  

with col2:
    fig1, ax1 = plt.subplots(figsize=(4, 3))
    sns.boxplot(data=df[['price_INR']], ax=ax1)
    ax1.set_title("Before Outlier Removal")
    st.pyplot(fig1, use_container_width=True)

# OUTLIER DETECTION

q1 = df['price_INR'].quantile(0.25)
q3 = df['price_INR'].quantile(0.75)
iqr = q3 - q1
lower_bound = q1 - 1.5 * iqr
upper_bound = q3 + 1.5 * iqr

st.write("Lower Bound:", lower_bound)
st.write("Upper Bound:", upper_bound)

outliers = df[(df['price_INR'] < lower_bound) | (df['price_INR'] > upper_bound)]
st.subheader("Outliers")
st.dataframe(outliers)


# REMOVE OUTLIERS

df = df[(df['price_INR'] >= lower_bound) & (df['price_INR'] <= upper_bound)]

st.subheader("Dataset After Outlier Removal")
st.dataframe(df)


# BOXPLOT AFTER OUTLIER REMOVAL

st.subheader("Boxplot After Outlier Removal")

col1, col2, col3 = st.columns([1, 2, 1]) 

with col2:
    fig, ax = plt.subplots(figsize=(4, 3))
    sns.boxplot(data=df[['price_INR']], ax=ax, showfliers=False)
    ax.set_title("After Outlier Removal")
    st.pyplot(fig)

# VALUE COUNTS

st.subheader("Value Counts")
st.write("Brand:", df['Brand'].value_counts())
st.write("Processor:", df['Processor'].value_counts())
st.write("RAM:", df['RAM_GB'].value_counts())
st.write("Storage:", df['Storage_GB'].value_counts())
st.write("Operating System:", df['Operating_System'].value_counts())
st.write("GPU:", df['GPU'].value_counts())
st.write("Rating:", df['Rating'].value_counts())


# OS CLEANUP

df['Operating_System'] = df['Operating_System'].replace({
    'Windows 11': 'Windows',
    'Windows 10': 'Windows'
})

# PROCESSOR ENCODING

df['Processor'] = df['Processor'].replace({
    'Intel i3': 1,
    'Intel i5': 2,
    'Intel i7': 3,
    'AMD Ryzen 3': 1,
    'AMD Ryzen 5': 2,
    'AMD Ryzen 7': 3
})

# GPU ENCODING

df['GPU'] = df['GPU'].replace({
    'Integrated': 0,
    'NVIDIA GTX 1650': 1,
    'NVIDIA RTX 3050': 2,
    'AMD Radeon': 3
})

# ONE HOT ENCODING (Brand)

encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
brand_encoded = encoder.fit_transform(df[['Brand']])
brand_encoded_df = pd.DataFrame(
    brand_encoded,
    columns=encoder.get_feature_names_out(['Brand'])
)

df = pd.concat([df.reset_index(drop=True), brand_encoded_df.reset_index(drop=True)], axis=1)
df.drop('Brand', axis=1, inplace=True)

# OS FINAL ENCODING

df['Operating_System'] = df['Operating_System'].replace({
    'Windows': 1,
    'macOS': 2,
    'Linux': 3
})

# HANDLE MISSING VALUES

# Fill numeric NaN with median
df = df.fillna(df.median(numeric_only=True))

# Fill any remaining NaN with 0
df = df.fillna(0)

# SPLIT DATA

X = df.drop(['price_INR', 'Price_USD'], axis=1)
y = df['price_INR']

st.write("Final Feature Check:")
st.write(X.isnull().sum())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# MODEL TRAINING

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

# METRICS

mse = mean_squared_error(y_test, y_pred)
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Evaluation")

col1, col2, col3 = st.columns(3)
col1.metric("MSE", round(mse, 2))
col2.metric("MAE", round(mae, 2))
col3.metric("R2 Score", round(r2, 4))

st.write("Final Processed Dataset:")
st.write(df)