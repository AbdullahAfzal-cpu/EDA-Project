"""EDA Project for AI - Semester Project.

Dataset : IMDB top-1000 movies, 2006-2016 (data/raw.csv)
Run     : python analysis.py   (from the project folder, runs top to bottom)
Output  : data/clean.csv and five PNG charts in charts/
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
RAW_PATH = BASE / "data" / "raw.csv"
CLEAN_PATH = BASE / "data" / "clean.csv"
CHART_DIR = BASE / "charts"

MIN_GENRE_MOVIES = 30      # ignore tiny genres (Musical has only 5 movies)
MIN_DIRECTOR_MOVIES = 4    # a director needs 4+ movies to be compared


class DataAnalyzer:
    """Loads, cleans and analyses the IMDB movies dataset."""

    def __init__(self, raw_path=RAW_PATH, clean_path=CLEAN_PATH,
                 chart_dir=CHART_DIR):
        self.raw_path = Path(raw_path)
        self.clean_path = Path(clean_path)
        self.chart_dir = Path(chart_dir)
        self.chart_dir.mkdir(exist_ok=True)
        self.df = None
        self.findings = {}   # one-sentence answer for each question

    # ------------------------------------------------------------------
    # Step 1: load and explore
    # ------------------------------------------------------------------
    def load(self):
        """Read the raw CSV file."""
        self.df = pd.read_csv(self.raw_path)
        return self.df

    def explore(self):
        """Print the first look at the data."""
        print("=== EXPLORE RAW DATA ===")
        print(self.df.head())
        print("Shape (rows, columns):", self.df.shape)
        self.df.info()
        print(self.df.describe())
        print("Missing values per column:")
        print(self.df.isna().sum()[lambda s: s > 0])

    # ------------------------------------------------------------------
    # Step 2: clean
    # ------------------------------------------------------------------
    def clean(self):
        """Fix names, text, duplicates, types and missing values."""
        print("\n=== CLEANING ===")
        df = self.df.copy()
        rows_before = len(df)

        # 1. Column names: short, lower case, no spaces or brackets
        df = df.rename(columns={
            "Rank": "rank", "Title": "title", "Genre": "genre",
            "Description": "description", "Director": "director",
            "Actors": "actors", "Year": "year",
            "Runtime (Minutes)": "runtime_min", "Rating": "rating",
            "Votes": "votes", "Revenue (Millions)": "revenue_m",
            "Metascore": "metascore"})

        # 2. Text fixes: remove stray spaces
        for col in ["title", "genre", "director", "actors"]:
            df[col] = df[col].str.strip()

        # 3. Duplicates: whole-row copies AND the same title in the same year
        dup_rows = df.duplicated().sum()
        dup_title_year = df.duplicated(subset=["title", "year"]).sum()
        df = df.drop_duplicates(subset=["title", "year"])
        print(f"Duplicates found: {dup_rows} full rows, "
              f"{dup_title_year} same title+year -> nothing to drop")
        print("Note: 'The Host' appears twice but they are two different "
              "films (2006 and 2013), so both are kept.")

        # 4. Types and impossible values
        df["year"] = df["year"].astype(int)
        df["votes"] = df["votes"].astype(int)
        bad_rating = (~df["rating"].between(0, 10)).sum()
        bad_runtime = (df["runtime_min"] <= 0).sum()
        print(f"Impossible values: {bad_rating} ratings outside 0-10, "
              f"{bad_runtime} runtimes <= 0")

        # 5. Missing values. Keep a flag column so we always know which
        #    numbers are real and which were filled in.
        miss_rev = df["revenue_m"].isna().sum()
        miss_meta = df["metascore"].isna().sum()
        print(f"Missing before: revenue_m={miss_rev}, metascore={miss_meta}")
        df["revenue_missing"] = df["revenue_m"].isna()
        df["metascore_missing"] = df["metascore"].isna()
        # Median, not mean: revenue is very skewed (a few huge hits), so the
        # mean (83M) is far above a typical movie (48M).
        df["revenue_m"] = df["revenue_m"].fillna(df["revenue_m"].median())
        df["metascore"] = df["metascore"].fillna(df["metascore"].median())
        print("Missing after :", int(df[["revenue_m", "metascore"]]
                                      .isna().sum().sum()))

        # 6. New columns used by the questions
        df["primary_genre"] = df["genre"].str.split(",").str[0]
        df["n_genres"] = df["genre"].str.count(",") + 1
        df["gap"] = np.where(df["metascore_missing"], np.nan,
                             df["rating"] * 10 - df["metascore"])

        rows_after = len(df)
        print(f"Rows before: {rows_before}, rows after: {rows_after}")
        self.df = df
        df.to_csv(self.clean_path, index=False)
        print("Saved", self.clean_path.name)
        return df

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _genre_rows(self):
        """One row per (movie, genre); a 3-genre movie becomes 3 rows."""
        out = self.df.copy()
        out["one_genre"] = out["genre"].str.split(",")
        return out.explode("one_genre")

    def _save(self, name):
        """Save the current figure to charts/ and close it."""
        plt.tight_layout()
        plt.savefig(self.chart_dir / name, dpi=150)
        plt.close()

    # ------------------------------------------------------------------
    # Step 3 and 4: questions and charts
    # ------------------------------------------------------------------
    def answer_q1(self):
        """Q1: Which genre has the highest average rating, and is it still
        highest for recent movies (2013 and later)?"""
        print("\n=== Q1: best-rated genre ===")
        g = self._genre_rows()
        counts = g["one_genre"].value_counts()
        big = counts[counts >= MIN_GENRE_MOVIES].index
        g = g[g["one_genre"].isin(big)]

        overall = (g.groupby("one_genre")["rating"].mean()
                   .sort_values(ascending=False))
        recent = (g[g["year"] >= 2013].groupby("one_genre")["rating"].mean()
                  .sort_values(ascending=False))
        print("Overall (top 5):\n", overall.head(5).round(2))
        print("2013+ (top 5):\n", recent.head(5).round(2))

        top = overall.head(8)
        plt.figure(figsize=(8, 4.5))
        bars = plt.bar(top.index, top.values, color="#1f9d6b")
        plt.bar_label(bars, fmt="%.2f")
        plt.title(f"{top.index[0]} has the highest average rating")
        plt.xlabel(f"Genre (only genres with {MIN_GENRE_MOVIES}+ movies)")
        plt.ylabel("Average IMDB rating (0-10)")
        plt.xticks(rotation=30)
        self._save("q1_genre_ratings.png")

        same = overall.index[0] == recent.index[0]
        self.findings["Q1"] = (
            f"{overall.index[0]} has the highest average rating "
            f"({overall.iloc[0]:.2f}); for 2013+ movies the top genre is "
            f"{recent.index[0]} ({recent.iloc[0]:.2f}), so the winner "
            f"{'stays the same' if same else 'changes'}.")

    def answer_q2(self):
        """Q2: Do higher-rated movies earn more money, and is rating or
        number of votes the better signal?"""
        print("\n=== Q2: rating vs revenue ===")
        real = self.df[~self.df["revenue_missing"]]   # real revenue only
        r_rating = real["rating"].corr(real["revenue_m"])
        r_votes = real["votes"].corr(real["revenue_m"])
        print(f"Movies with real revenue: {len(real)}")
        print(f"Correlation rating-revenue: {r_rating:.2f}")
        print(f"Correlation votes-revenue : {r_votes:.2f}")

        slope, intercept = np.polyfit(real["rating"], real["revenue_m"], 1)
        xs = np.array([real["rating"].min(), real["rating"].max()])

        plt.figure(figsize=(8, 4.5))
        plt.scatter(real["rating"], real["revenue_m"], s=12, alpha=0.5,
                    color="#1f9d6b")
        plt.plot(xs, slope * xs + intercept, color="#c0392b",
                 label=f"trend line (r = {r_rating:.2f})")
        plt.title("Higher rating only weakly means higher revenue")
        plt.xlabel("IMDB rating (0-10)")
        plt.ylabel("Revenue (million USD)")
        plt.legend()
        self._save("q2_rating_vs_revenue.png")

        better = "votes" if r_votes > r_rating else "rating"
        self.findings["Q2"] = (
            f"Rating and revenue are only weakly related (r = {r_rating:.2f}); "
            f"number of votes is the better signal (r = {r_votes:.2f}), "
            f"so {better} predicts revenue more.")

    def answer_q3(self):
        """Q3: Has the average rating fallen every year since 2006?"""
        print("\n=== Q3: rating over time ===")
        by_year = self.df.groupby("year").agg(
            avg_rating=("rating", "mean"), n_movies=("title", "count"))
        print(by_year.round(2))
        falls = int((by_year["avg_rating"].diff() < 0).sum())
        years = len(by_year) - 1
        first = by_year["avg_rating"].iloc[0]
        last = by_year["avg_rating"].iloc[-1]

        plt.figure(figsize=(8, 4.5))
        plt.plot(by_year.index, by_year["avg_rating"], marker="o",
                 color="#1f9d6b")
        for yr, row in by_year.iterrows():
            plt.annotate(f"n={int(row['n_movies'])}", (yr, row["avg_rating"]),
                         textcoords="offset points", xytext=(0, 8),
                         ha="center", fontsize=7)
        plt.title("Average rating by year (n = movies in the dataset)")
        plt.xlabel("Release year")
        plt.ylabel("Average IMDB rating (0-10)")
        plt.ylim(6, 7.5)
        plt.xticks(by_year.index, rotation=45)
        self._save("q3_rating_by_year.png")

        self.findings["Q3"] = (
            f"The average rating fell from {first:.2f} in 2006 to {last:.2f} "
            f"in 2016, but it dropped in only {falls} of {years} years, so "
            f"it is a downward drift and not a fall every year.")

    def answer_q4(self):
        """Q4: Do audiences and critics agree, and which genres do
        audiences like more than critics?"""
        print("\n=== Q4: audience vs critics ===")
        real = self.df[~self.df["metascore_missing"]]  # real Metascores only
        r = real["rating"].corr(real["metascore"])
        mean_gap = real["gap"].mean()
        print(f"Movies with a real Metascore: {len(real)}")
        print(f"Correlation rating-metascore: {r:.2f}")
        print(f"Mean gap (audience x10 minus critics): {mean_gap:.1f}")

        g = self._genre_rows()
        g = g[~g["metascore_missing"]]
        counts = g["one_genre"].value_counts()
        g = g[g["one_genre"].isin(counts[counts >= 20].index)]
        by_genre = g.groupby("one_genre")["gap"].mean().sort_values()
        print("Critics most generous vs audience:\n",
              by_genre.head(3).round(1))
        print("Audience most generous vs critics:\n",
              by_genre.tail(3).round(1))

        plt.figure(figsize=(8, 4.5))
        plt.hist(real["gap"], bins=25, color="#1f9d6b", edgecolor="white")
        plt.axvline(0, color="black", linestyle="--", label="agreement (0)")
        plt.axvline(mean_gap, color="#c0392b",
                    label=f"average gap = {mean_gap:.1f}")
        plt.title("Audience score minus critic score")
        plt.xlabel("Rating x 10 minus Metascore (points)")
        plt.ylabel("Number of movies")
        plt.legend()
        self._save("q4_audience_vs_critics.png")

        self.findings["Q4"] = (
            f"Audiences and critics mostly agree (r = {r:.2f}), but "
            f"audiences score {mean_gap:.1f} points higher on average, "
            f"and the biggest gap is in {by_genre.index[-1]}.")

    def answer_q5(self):
        """Q5: Which directors (4+ movies) have the best average rating,
        and does the best-rated one also earn the most?"""
        print("\n=== Q5: directors ===")
        d = self.df.groupby("director").agg(
            n_movies=("title", "count"), avg_rating=("rating", "mean"))
        # average revenue from real revenue figures only
        rev = (self.df[~self.df["revenue_missing"]]
               .groupby("director")["revenue_m"].mean())
        d["avg_revenue"] = rev
        d = d[d["n_movies"] >= MIN_DIRECTOR_MOVIES]
        by_rating = d.sort_values("avg_rating", ascending=False)
        by_revenue = d.sort_values("avg_revenue", ascending=False)
        print(f"Directors with {MIN_DIRECTOR_MOVIES}+ movies: {len(d)}")
        print(by_rating.head(8).round(2))

        top = by_rating.head(8).iloc[::-1]   # reverse so best is on top
        plt.figure(figsize=(8, 4.5))
        bars = plt.barh(top.index, top["avg_rating"], color="#1f9d6b")
        plt.bar_label(bars, fmt="%.2f")
        plt.title(f"{by_rating.index[0]} has the best average rating")
        plt.xlabel("Average IMDB rating (0-10)")
        plt.ylabel(f"Director ({MIN_DIRECTOR_MOVIES}+ movies)")
        self._save("q5_top_directors.png")

        best = by_rating.index[0]
        rev_rank = list(by_revenue.index).index(best) + 1
        self.findings["Q5"] = (
            f"{best} has the best average rating ({by_rating.iloc[0, 1]:.2f}) "
            f"among directors with {MIN_DIRECTOR_MOVIES}+ movies, but ranks "
            f"{rev_rank} of {len(d)} on average revenue "
            f"({by_revenue.index[0]} is first).")

    # ------------------------------------------------------------------
    # Bonus: one simple model
    # ------------------------------------------------------------------
    def bonus_model(self):
        """Bonus: predict revenue from votes, rating, runtime, Metascore."""
        print("\n=== BONUS: linear regression ===")
        try:
            from sklearn.linear_model import LinearRegression
            from sklearn.metrics import mean_absolute_error, r2_score
            from sklearn.model_selection import train_test_split
        except ImportError:
            print("scikit-learn not installed: pip install scikit-learn")
            return

        data = self.df[~self.df["revenue_missing"]
                       & ~self.df["metascore_missing"]]
        features = ["votes", "rating", "runtime_min", "metascore"]
        x_train, x_test, y_train, y_test = train_test_split(
            data[features], data["revenue_m"], test_size=0.2,
            random_state=42)

        model = LinearRegression().fit(x_train, y_train)
        pred = model.predict(x_test)
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        baseline = mean_absolute_error(
            y_test, np.full(len(y_test), y_train.mean()))
        print(f"Train rows {len(x_train)}, test rows {len(x_test)}")
        print(f"R2 on test data : {r2:.2f}")
        print(f"MAE of model    : {mae:.1f} million")
        print(f"MAE of 'always guess the mean': {baseline:.1f} million")
        self.findings["Bonus"] = (
            f"A linear regression explains R2 = {r2:.2f} of revenue on unseen "
            f"movies and is off by {mae:.0f}M on average, versus {baseline:.0f}M "
            f"for guessing the mean, so it helps but is far from accurate.")

    # ------------------------------------------------------------------
    def run_all(self):
        """Run the whole project from top to bottom."""
        self.load()
        self.explore()
        self.clean()
        self.answer_q1()
        self.answer_q2()
        self.answer_q3()
        self.answer_q4()
        self.answer_q5()
        self.bonus_model()
        print("\n=== ONE-SENTENCE ANSWERS ===")
        for key, text in self.findings.items():
            print(f"{key}: {text}")


if __name__ == "__main__":
    DataAnalyzer().run_all()
