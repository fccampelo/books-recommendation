import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error

DATA_DIR = os.path.join(os.path.dirname(__file__), '..', 'data')


def load_data():
    books = pd.read_csv(
        os.path.join(DATA_DIR, 'Books.csv'),
        sep=';', encoding='latin-1', on_bad_lines='skip',
        dtype={'Year-Of-Publication': str}
    )
    users = pd.read_csv(
        os.path.join(DATA_DIR, 'Users.csv'),
        sep=';', encoding='latin-1', on_bad_lines='skip'
    )
    ratings = pd.read_csv(
        os.path.join(DATA_DIR, 'Ratings.csv'),
        sep=';', encoding='latin-1', on_bad_lines='skip'
    )
    return books, users, ratings


def compute_sparsity(ratings_df, user_col='User-ID', item_col='ISBN'):
    n_users = ratings_df[user_col].nunique()
    n_items = ratings_df[item_col].nunique()
    n_ratings = len(ratings_df)
    sparsity = 1 - (n_ratings / (n_users * n_items))
    return sparsity, n_users, n_items, n_ratings


def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))


def mae(y_true, y_pred):
    return mean_absolute_error(y_true, y_pred)


def precision_at_k(recommended, relevant, k=10):
    top_k = recommended[:k]
    hits = sum(1 for item in top_k if item in relevant)
    return hits / k


def set_plot_style():
    sns.set_theme(style='whitegrid', palette='muted')
    plt.rcParams['figure.figsize'] = (10, 5)
    plt.rcParams['axes.titlesize'] = 13
