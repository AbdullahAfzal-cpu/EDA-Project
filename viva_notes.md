# Viva notes: answers every member should be able to give

Why did we fill missing values instead of dropping them? Dropping 128 + 64 rows would lose movies we still need for the rating, genre and year questions. We filled with the median (not the mean, because revenue is skewed: mean 83M, median 48M) and added revenue_missing and metascore_missing columns. Any question about revenue or Metascore (Q2, Q4, Q5, bonus) uses only the rows where the flag is False, so filled numbers never change an answer.

What does df.groupby("director")["rating"].mean() do? It splits the table into one group per director and returns the average rating of each group.

Why explode the genre column? One movie has up to three genres. Splitting on commas and exploding gives one row per movie and genre, so a movie counts once in each of its genres.

Why a histogram in Q4 and a bar chart in Q1? Q4 shows how one number (the gap) is spread over 936 movies, which is what a histogram is for. Q1 compares one average for each category, which is what a bar chart is for.

Why a line chart in Q3? Year is ordered time, and a line shows direction over time. The n= labels show that 2016 has 297 movies and 2006 has 44, so early years are noisier.

Why only genres with 30+ movies and directors with 4+ movies? An average of 2 or 3 movies can be extreme by luck (Musical has only 5 movies).

What would change the answer to Q2? Using log of revenue or removing the few huge hits would change the correlations; adding more movies, or using all movies instead of the top 1000, could too.

Why is the bonus model weak? R2 = 0.39 means it explains about 40 percent of revenue differences. Revenue also depends on budget, marketing and franchise, which this dataset does not have.

Show your own commits: open the repo on GitHub, click Commits, and filter by your username. Each member needs at least 3.
