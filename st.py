import joblib
import pandas as pd
import streamlit as st

st.title("Przewidywanie dochodu")
st.write("Model Gradient Boosting ocenia, czy osoba zarabia powyżej 50 tys. USD rocznie.")


@st.cache_resource
def wczytaj_model():
    return joblib.load("model.joblib")


dane = wczytaj_model()
kat = dane["kategorie"]

# Form 
st.subheader("Dane osoby")
age = st.number_input("Wiek", min_value=17, max_value=90, value=35)
poziomy = {
    "Przedszkole": 1,
    "Klasy 1-4": 2,
    "Klasy 5-6": 3,
    "Klasy 7-8": 4,
    "Klasa 9": 5,
    "Klasa 10": 6,
    "Klasa 11": 7,
    "Klasa 12 (bez matury)": 8,
    "Szkoła średnia (HS-grad)": 9,
    "Rozpoczęte studia (Some-college)": 10,
    "Dyplom zawodowy (Assoc-voc)": 11,
    "Dyplom akademicki (Assoc-acdm)": 12,
    "Licencjat (Bachelors)": 13,
    "Magister (Masters)": 14,
    "Szkoła zawodowa po studiach (Prof-school)": 15,
    "Doktorat (Doctorate)": 16,
}
wybor = st.selectbox("Wykształcenie", list(poziomy), index=9)
education_num = poziomy[wybor]
hours = st.number_input("Godziny pracy w tygodniu", min_value=1, max_value=168, value=40)
gain = st.number_input("Zysk kapitałowy (USD)", min_value=0, max_value=100000, value=0,
                       help="Roczny zysk ze sprzedaży akcji, nieruchomości itp. Większość osób ma 0.")
loss = st.number_input("Strata kapitałowa (USD)", min_value=0, max_value=5000, value=0,
                       help="Roczna strata ze sprzedaży akcji, nieruchomości itp. Większość osób ma 0.")

workclass = st.selectbox("Forma zatrudnienia", kat["workclass"])
marital = st.selectbox("Stan cywilny", kat["marital-status"])
occupation = st.selectbox("Zawód", kat["occupation"])
relationship = st.selectbox("Rola w gospodarstwie domowym", kat["relationship"])
race = st.selectbox("Rasa", kat["race"])
sex = st.selectbox("Płeć", kat["sex"])
country = st.selectbox("Kraj pochodzenia", kat["native-country"], index=kat["native-country"].index("United-States"))

st.subheader("Wybierz próg")
progi = {
    "Domyślny (0.5)": 0.5,
    "Marketing, max F1 (0.668)": 0.668,
    "Kredyty, precision >= 0.8 (0.783)": 0.783,
}
prog = progi[st.selectbox("Próg decyzyjny", list(progi))]

if st.button("Przewiduj"):
    # 1. Jeden wiersz z danymi, nazwy kolumn jak w zbiorze danych
    osoba = pd.DataFrame([{
        "age": age,
        "workclass": workclass,
        "education-num": education_num,
        "marital-status": marital,
        "occupation": occupation,
        "relationship": relationship,
        "race": race,
        "sex": sex,
        "capital-gain": gain,
        "capital-loss": loss,
        "hours-per-week": hours,
        "native-country": country,
    }])

    # Ten sam preprocessing co w train.py
    X = pd.get_dummies(osoba, dtype=int)
    X = X.reindex(columns=dane["columns"], fill_value=0)
    X[dane["num_cols"]] = dane["scaler"].transform(X[dane["num_cols"]])

    # Predykcja
    p = dane["model"].predict_proba(X)[0, 1]

    if p >= prog:
        st.success("Wynik: dochód powyżej 50K USD rocznie.")
    else:
        st.info("Wynik: dochód nie przekracza 50K USD rocznie.")
    st.progress(float(p), text=f"Pewność modelu dla >50K: {p:.0%}")