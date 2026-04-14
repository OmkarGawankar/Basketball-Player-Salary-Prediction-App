import streamlit as st
import pickle
import pandas as pd
import numpy as np
from PIL import Image
import time

# Load the model
model = pickle.load(open("model.sav", "rb"))

# Set a threshold for salary
BASE_SALARY_THRESHOLD = 0

# Encodingsstreamlit
FEATURE_ENCODINGS = {
    "team": {
        0: "Atlanta Hawks",
        1: "Boston Celtics",
        2: "Brooklyn Nets",
        3: "Charlotte Hornets",
        4: "Chicago Bulls",
        5: "Cleveland Cavaliers",
        6: "Dallas Mavericks",
        7: "Denver Nuggets",
        8: "Detroit Pistons",
        9: "Golden State Warriors",
        10: "Houston Rockets",
        11: "Indiana Pacers",
        12: "Los Angeles Clippers",
        13: "Los Angeles Lakers",
        14: "Memphis Grizzlies",
        15: "Miami Heat",
        16: "Milwaukee Bucks",
        17: "Minnesota Timberwolves",
        18: "New Orleans Pelicans",
        19: "New York Knicks",
        20: "Oklahoma City Thunder",
        21: "Orlando Magic",
        22: "Philadelphia 76ers",
        23: "Phoenix Suns",
        24: "Portland Trail Blazers",
        25: "Sacramento Kings",
        26: "San Antonio Spurs",
        27: "Toronto Raptors",
        28: "Utah Jazz",
        29: "Washington Wizards",
    },
    "position": {0: "C", 1: "C-F", 2: "F", 3: "F-C", 4: "F-G", 5: "G", 6: "G-F"},
    "country": {0: "Australia", 1: "Canada", 2: "Others", 3: "USA"},
}

# Set page title and favicon
st.set_page_config(
    page_title="Basketball Player Salary Prediction", page_icon=":money_with_wings:"
)

# Page layout
st.title("Player Salary Prediction")
st.sidebar.header("Player Data")

# Add a background image
image = Image.open("bb.jpg")
st.image(image, caption="", use_column_width=True)

# FUNCTION
def user_report():
    rating = st.sidebar.slider(
        "Rating",
        50,
        100,
        60,
        help="Select the player's rating (50-100).Higher ratings usually lead to higher salaries.",
    )
    jersey = st.sidebar.slider(
        "Jersey", 0, 100, 1, help="Select the player's jersey number (0-100)."
    )
    # Use selectbox for categorical variables
    team = st.sidebar.selectbox(
        "Team", list(FEATURE_ENCODINGS['team'].values()), help="Select the team the player is associated with."
    )
    position = st.sidebar.selectbox(
        "Position", list(FEATURE_ENCODINGS['position'].values()), help="Select the player's position."
    )
    country = st.sidebar.selectbox(
        "Country", list(FEATURE_ENCODINGS['country'].values()), help="Select the player's country."
    )
    draft_year = st.sidebar.slider(
        "Draft Year",
        2000,
        2020,
        2000,
        help="Select the year the player was drafted (2000-2020).",
    )
    draft_round = st.sidebar.slider(
        "Draft Round",
        1,
        10,
        1,
        help="Select the round in which the player was drafted (1-10).",
    )
    draft_peak = st.sidebar.slider(
        "Draft Peak",
        1,
        30,
        1,
        help="Select the peak position in the draft for the player (1-30).",
    )

    # Reverse mapping for selected values
    selected_team = list(FEATURE_ENCODINGS['team'].keys())[list(FEATURE_ENCODINGS['team'].values()).index(team)]
    selected_position = list(FEATURE_ENCODINGS['position'].keys())[list(FEATURE_ENCODINGS['position'].values()).index(position)]
    selected_country = list(FEATURE_ENCODINGS['country'].keys())[list(FEATURE_ENCODINGS['country'].values()).index(country)]

    user_report_data = {
        "rating": rating,
        "jersey": jersey,
        "team": selected_team,
        "position": selected_position,
        "country": selected_country,
        "draft_year": draft_year,
        "draft_round": draft_round,
        "draft_peak": draft_peak,
    }
    report_data = pd.DataFrame(user_report_data, index=[0])
    return report_data


# Get user data
user_data = user_report()

# Display user data
st.header("Player Data")
st.write(user_data)

# Predict salary
salary = model.predict(user_data)
if salary[0] < -300000:
    st.error(
        "Salary Prediction Unavailable: Please check the input stats and try again."
    )
else:
    formatted_salary = "${:,.2f}".format(np.round(salary[0], 2))
    st.subheader(f"Predicted Salary: {formatted_salary}")

    # Provide warnings and suggestions
    if salary[0] < BASE_SALARY_THRESHOLD:
        st.warning("Attention: The predicted salary is below the expected threshold.")
        st.info(
            "Consider improving stats like Rating to increase the player's market value."
        )
