import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score



st.set_page_config(
    page_title="Iris Flower Classification",
    page_icon="🌸",
    layout="wide"
)



st.markdown("""
<style>

.main {
    background-color: #0f172a;
    color: white;
}

h1, h2, h3 {
    color: #38bdf8;
}

.stButton>button {
    background: linear-gradient(to right, #2563eb, #06b6d4);
    color: white;
    border-radius: 10px;
    border: none;
    padding: 12px 25px;
    font-size: 16px;
    font-weight: bold;
}

.metric-box {
    background-color: #1e293b;
    padding: 20px;
    border-radius: 15px;
    text-align: center;
    color: white;
    box-shadow: 0px 0px 15px rgba(0,0,0,0.3);
}

</style>
""", unsafe_allow_html=True)



st.title("🌸 Iris Flower Classification Dashboard")

st.write("""
Interactive Machine Learning Web Application using
Python, Scikit-learn, Pandas and Streamlit.
""")



st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload iris.csv",
    type=["csv"]
)



if uploaded_file is not None:

    # Load data
    df = pd.read_csv(uploaded_file)

    # Remove Id column
    if "Id" in df.columns:
        df = df.drop("Id", axis=1)

    

    st.subheader("📊 Dataset Preview")

    st.dataframe(df.head())

    

    X = df.drop("Species", axis=1)
    y = df["Species"]

    

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )

    model.fit(X_train, y_train)

   

    y_pred = model.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)

    

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Total Rows</h3>
            <h2>{df.shape[0]}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Features</h3>
            <h2>{X.shape[1]}</h2>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="metric-box">
            <h3>Accuracy</h3>
            <h2>{accuracy*100:.2f}%</h2>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    

    st.subheader("📈 Data Visualization")

    chart1, chart2 = st.columns(2)

    # Species Distribution
    with chart1:

        fig1, ax1 = plt.subplots()

        species_counts = df["Species"].value_counts()

        ax1.pie(
            species_counts,
            labels=species_counts.index,
            autopct='%1.1f%%'
        )

        ax1.set_title("Species Distribution")

        st.pyplot(fig1)

    # Sepal Length Chart
    with chart2:

        fig2, ax2 = plt.subplots()

        ax2.bar(
            df["Species"],
            df["SepalLengthCm"]
        )

        ax2.set_title("Sepal Length by Species")
        ax2.set_xlabel("Species")
        ax2.set_ylabel("Sepal Length")

        st.pyplot(fig2)

    

    st.divider()

    st.subheader("🔍 Predict Flower Species")

    col1, col2 = st.columns(2)

    with col1:

        sepal_length = st.slider(
            "Sepal Length",
            0.0, 10.0, 5.1
        )

        sepal_width = st.slider(
            "Sepal Width",
            0.0, 10.0, 3.5
        )

    with col2:

        petal_length = st.slider(
            "Petal Length",
            0.0, 10.0, 1.4
        )

        petal_width = st.slider(
            "Petal Width",
            0.0, 10.0, 0.2
        )

   

    if st.button("🌸 Predict Flower"):

        sample = np.array([[
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]])

        prediction = model.predict(sample)

        st.success(
            f"✅ Predicted Flower Species: {prediction[0]}"
        )

    

        st.subheader("📊 Input Feature Visualization")

        fig3, ax3 = plt.subplots()

        features = [
            "Sepal Length",
            "Sepal Width",
            "Petal Length",
            "Petal Width"
        ]

        values = [
            sepal_length,
            sepal_width,
            petal_length,
            petal_width
        ]

        ax3.bar(features, values)

        ax3.set_title("Input Feature Values")

        st.pyplot(fig3)

else:

    st.info("⬅️ Upload iris.csv file from sidebar")


st.divider()

st.markdown("""
<center>
Made By DHRUV PATEL
</center>
""", unsafe_allow_html=True)