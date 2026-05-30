import tkinter as tk
from tkinter import messagebox
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
movies = pd.read_csv("tmdb_5000_movies.csv")
data = movies[['budget', 'popularity', 'runtime', 'vote_average']]
data = data.dropna()
X = data[['budget', 'popularity', 'runtime']]
y = data['vote_average']
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)
model.fit(X_train, y_train)
def predict_rating():
  try:

        budget = float(entry_budget.get())
        popularity = float(entry_popularity.get())
        runtime = float(entry_runtime.get())

        new_movie = pd.DataFrame({
            'budget': [budget],
            'popularity': [popularity],
            'runtime': [runtime]
        })

        prediction = model.predict(new_movie)

        result_label.config(
            text=f"⭐ Predicted Rating : {round(prediction[0],2)} / 10"
        )

    except:

        messagebox.showerror(
            "Error",
            "Please enter valid numeric values"
        )

# =====================================
# GRAPH FUNCTION
# =====================================

def show_graphs():

    y_pred = model.predict(X_test)

    # Create 2x2 layout
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # =====================================
    # GRAPH 1
    # =====================================

    axes[0,0].scatter(y_test, y_pred)

    axes[0,0].set_title("Actual vs Predicted")

    axes[0,0].set_xlabel("Actual Rating")

    axes[0,0].set_ylabel("Predicted Rating")

    axes[0,0].grid(True)

    # =====================================
    # GRAPH 2
    # =====================================

    axes[0,1].scatter(
        data['popularity'],
        data['vote_average']
    )

    axes[0,1].set_title("Popularity vs Rating")

    axes[0,1].set_xlabel("Popularity")

    axes[0,1].set_ylabel("Rating")

    axes[0,1].grid(True)

    # =====================================
    # GRAPH 3
    # =====================================

    axes[1,0].scatter(
        data['budget'],
        data['vote_average']
    )

    axes[1,0].set_title("Budget vs Rating")

    axes[1,0].set_xlabel("Budget")

    axes[1,0].set_ylabel("Rating")

    axes[1,0].grid(True)

    # =====================================
    # GRAPH 4
    # =====================================

    axes[1,1].scatter(
        data['runtime'],
        data['vote_average']
    )

    axes[1,1].set_title("Runtime vs Rating")

    axes[1,1].set_xlabel("Runtime")

    axes[1,1].set_ylabel("Rating")

    axes[1,1].grid(True)

    # Adjust Layout
    plt.tight_layout()

    # Show Graphs
    plt.show()

# =====================================
# MAIN WINDOW
# =====================================

root = tk.Tk()

root.title("Movie Rating Prediction")

root.geometry("750x700")

root.configure(bg="#0f172a")

# =====================================
# TITLE
# =====================================

title = tk.Label(
    root,
    text="🎬 MOVIE RATING PREDICTION",
    font=("Arial", 24, "bold"),
    bg="#0f172a",
    fg="#38bdf8"
)

title.pack(pady=20)

# =====================================
# SUBTITLE
# =====================================

subtitle = tk.Label(
    root,
    text="Machine Learning Based Movie Rating Predictor",
    font=("Arial", 13),
    bg="#0f172a",
    fg="white"
)

subtitle.pack(pady=5)

# =====================================
# INPUT FRAME
# =====================================

frame = tk.Frame(
    root,
    bg="#1e293b",
    padx=40,
    pady=40
)

frame.pack(pady=30)

# =====================================
# BUDGET INPUT
# =====================================

budget_label = tk.Label(
    frame,
    text="💰 Movie Budget",
    font=("Arial", 14, "bold"),
    bg="#1e293b",
    fg="white"
)

budget_label.grid(row=0, column=0, sticky="w")

entry_budget = tk.Entry(
    frame,
    font=("Arial", 14),
    width=30
)

entry_budget.grid(row=1, column=0, pady=10)

# =====================================
# POPULARITY INPUT
# =====================================

popularity_label = tk.Label(
    frame,
    text="🔥 Popularity Score",
    font=("Arial", 14, "bold"),
    bg="#1e293b",
    fg="white"
)

popularity_label.grid(row=2, column=0, sticky="w")

entry_popularity = tk.Entry(
    frame,
    font=("Arial", 14),
    width=30
)

entry_popularity.grid(row=3, column=0, pady=10)

# =====================================
# RUNTIME INPUT
# =====================================

runtime_label = tk.Label(
    frame,
    text="⏱ Runtime (Minutes)",
    font=("Arial", 14, "bold"),
    bg="#1e293b",
    fg="white"
)

runtime_label.grid(row=4, column=0, sticky="w")

entry_runtime = tk.Entry(
    frame,
    font=("Arial", 14),
    width=30
)

entry_runtime.grid(row=5, column=0, pady=10)

# =====================================
# BUTTON FRAME
# =====================================

button_frame = tk.Frame(
    root,
    bg="#0f172a"
)

button_frame.pack(pady=20)

# =====================================
# PREDICT BUTTON
# =====================================

predict_button = tk.Button(
    button_frame,
    text="Predict Rating",
    font=("Arial", 14, "bold"),
    bg="#06b6d4",
    fg="white",
    padx=20,
    pady=10,
    bd=0,
    command=predict_rating
)

predict_button.grid(row=0, column=0, padx=20)

# =====================================
# GRAPH BUTTON
# =====================================

graph_button = tk.Button(
    button_frame,
    text="Show Graphs",
    font=("Arial", 14, "bold"),
    bg="#22c55e",
    fg="white",
    padx=20,
    pady=10,
    bd=0,
    command=show_graphs
)

graph_button.grid(row=0, column=1, padx=20)

# =====================================
# RESULT LABEL
# =====================================

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 20, "bold"),
    bg="#0f172a",
    fg="#00ffcc"
)

result_label.pack(pady=30)

# =====================================
# FOOTER
# =====================================

footer = tk.Label(
    root,
    text="Developed using Python • Machine Learning • Random Forest",
    font=("Arial", 10),
    bg="#0f172a",
    fg="gray"
)

footer.pack(side="bottom", pady=15)

# =====================================
# RUN APPLICATION
# =====================================

root.mainloop()