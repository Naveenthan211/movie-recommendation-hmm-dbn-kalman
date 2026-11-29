"""Generates the synthetic movie-rating dataset (dataset/movies_ratings.csv)."""
import os
import numpy as np
import pandas as pd

CATALOG = {
    "Action": ["Avengers", "Iron Man", "Mad Max Fury Road", "John Wick", "Gladiator",
               "Die Hard", "The Dark Knight", "Top Gun Maverick", "Skyfall", "Mission Impossible",
               "Black Panther", "Wonder Woman", "Logan", "Casino Royale", "Terminator 2",
               "Speed", "Heat", "RRR", "Kill Bill", "Spider-Man No Way Home"],
    "Romance": ["Titanic", "The Notebook", "La La Land", "Pride and Prejudice", "Casablanca",
                "Before Sunrise", "Notting Hill", "Pretty Woman", "Roman Holiday", "About Time",
                "Dilwale Dulhania Le Jayenge", "Me Before You", "Sleepless in Seattle", "Ghost",
                "The Fault in Our Stars", "A Walk to Remember", "Jab We Met", "Love Actually",
                "Silver Linings Playbook", "Eternal Sunshine"],
    "Thriller": ["Joker", "Se7en", "Gone Girl", "Shutter Island", "Prisoners",
                 "Zodiac", "Nightcrawler", "The Silence of the Lambs", "Memento", "Oldboy",
                 "Drishyam", "Parasite", "Searching", "Fight Club", "Wind River",
                 "Sicario", "No Country for Old Men", "Split", "Rear Window", "Psycho"],
    "Animation": ["Toy Story", "Frozen", "Finding Nemo", "Coco", "Inside Out",
                  "The Lion King", "Up", "Moana", "Zootopia", "Shrek",
                  "Spirited Away", "Your Name", "Ratatouille", "WALL-E", "Kung Fu Panda",
                  "How to Train Your Dragon", "Tangled", "Big Hero 6", "Encanto", "Into the Spider-Verse"],
    "Sci-Fi": ["Interstellar", "Inception", "The Matrix", "Dune", "Arrival",
               "Blade Runner 2049", "Ex Machina", "Gravity", "The Martian", "Star Wars",
               "Avatar", "Edge of Tomorrow", "District 9", "Minority Report", "Moon",
               "Back to the Future", "Alien", "Looper", "Tenet", "Her"],
    "Comedy": ["The Hangover", "Superbad", "Home Alone", "Mrs. Doubtfire", "Step Brothers",
               "Bridesmaids", "Anchorman", "Ferris Bueller's Day Off", "Groundhog Day", "Rush Hour",
               "3 Idiots", "The Mask", "Dumb and Dumber", "Mean Girls", "21 Jump Street",
               "Knives Out", "Jojo Rabbit", "The Grand Budapest Hotel", "Hera Pheri", "Zombieland"],
    "Horror": ["The Conjuring", "Hereditary", "Get Out", "A Quiet Place", "It",
               "The Shining", "Insidious", "Midsommar", "The Exorcist", "Scream",
               "Halloween", "Sinister", "Annabelle", "The Ring", "Train to Busan",
               "Us", "The Babadook", "Smile", "Talk to Me", "The Others"],
    "Drama": ["The Shawshank Redemption", "Forrest Gump", "The Godfather", "Schindler's List", "Whiplash",
              "A Beautiful Mind", "The Pursuit of Happyness", "Green Book", "Dangal", "Taare Zameen Par",
              "12 Years a Slave", "Moonlight", "Manchester by the Sea", "Good Will Hunting", "The Social Network",
              "Gladiator II", "Oppenheimer", "Joker Folie", "Marriage Story", "Room"],
    "Fantasy": ["The Lord of the Rings", "Harry Potter", "Pan's Labyrinth", "The Princess Bride", "Stardust",
                "Narnia", "Fantastic Beasts", "The Hobbit", "Maleficent", "Doctor Strange",
                "Bahubali", "Life of Pi", "Big Fish", "Coraline", "Willow",
                "The Shape of Water", "Eragon", "Percy Jackson", "Alice in Wonderland", "Hugo"],
    "Documentary": ["Planet Earth", "My Octopus Teacher", "Free Solo", "13th", "Blackfish",
                    "The Social Dilemma", "Our Planet", "Senna", "Won't You Be My Neighbor", "Icarus",
                    "March of the Penguins", "Man on Wire", "Amy", "Cosmos", "Jiro Dreams of Sushi",
                    "The Act of Killing", "Super Size Me", "An Inconvenient Truth", "Dig!", "Honeyland"],
}

movies, mid = [], 101
for genre, titles in CATALOG.items():
    for title in titles:
        movies.append((mid, title, genre))
        mid += 1
genres = list(CATALOG)

N_USERS = 1000
N_RATED = 50


def make_dataset(seed=42, n_users=N_USERS, n_rated=N_RATED):
    np.random.seed(seed)
    rows = []
    for user_id in range(1, n_users + 1):
        preferred = np.random.choice(genres)
        bias = np.random.normal(0, 0.3)
        mood = 0.0
        chosen = np.random.choice(len(movies), n_rated, replace=False)
        for timestamp, idx in enumerate(chosen, start=1):
            movie_id, title, genre = movies[idx]
            mood = 0.85 * mood + np.random.normal(0, 0.35)
            if genre == preferred:
                rating = np.random.normal(4.3, 0.5)
            else:
                rating = np.random.normal(3.0, 1.0)
            rating = np.clip(rating + bias + mood, 0.5, 5.0)
            rating = round(rating * 2) / 2
            rows.append([user_id, movie_id, title, genre, rating, timestamp])
    return pd.DataFrame(rows, columns=["user_id", "movie_id", "movie_title",
                                       "genre", "rating", "timestamp"])


if __name__ == "__main__":
    data = make_dataset()
    os.makedirs("dataset", exist_ok=True)
    data.to_csv("dataset/movies_ratings.csv", index=False)
    print("Dataset created successfully!")
    print("Users:", data["user_id"].nunique(), "| Movies:", len(movies),
          "| Genres:", len(genres), "| Ratings:", len(data))
    print(data.head(10).to_string(index=False))
