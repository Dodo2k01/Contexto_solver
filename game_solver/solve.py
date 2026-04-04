import json

import requests as r
import random
import numpy as np
import spacy
from wordfreq import word_frequency
from gensim.models import KeyedVectors
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent
guess_url = 'https://api.contexto.me/machado/en/game'
model = KeyedVectors.load(f"{BASE_DIR}/embeddings/filtered_model.kv")
nlp = spacy.load("en_core_web_sm")

max_rank_encountered = 80000

def solve_contexto(game_id, vocab):
    if not isinstance(vocab, list):
        vocab = list(vocab)
    possible_solutions = vocab
    guesses = {}
    while not 0 in guesses.values():
        next_guess = find_best_move(possible_solutions, guesses)
        outcome_guess = make_guess(game_id, next_guess)
        if outcome_guess is None:
            if next_guess in possible_solutions:
                possible_solutions.remove(next_guess)
            if get_lemma_ver(next_guess) in possible_solutions:
                possible_solutions.remove(get_lemma_ver(next_guess))
            continue
        guesses[outcome_guess['lemma']] = outcome_guess['distance']
        possible_solutions = update_possible_solutions_v2(possible_solutions, guesses)
    print(f'Game solved in {len(guesses)} tries!')


def make_guess(game_id, guess):
    global max_rank_encountered
    response = r.get(f'{guess_url}/{game_id}/{guess}').json()
    print(response)
    print()
    if 'error' in response:
        print(f'word {guess} not recognized by contexto!')
        return None
    if response['distance'] > max_rank_encountered:
        print(f"New max distance encountered! New best guess: {response['lemma']}, with rank {response['distance']}")
        max_rank_encountered = response['distance']
    return response

def sort_based_on_frequency(word_list, top_n_words=None):
    if not isinstance(word_list, list):
        word_list = list(word_list)
    word_list.sort(key=lambda w: word_frequency(w, 'en'), reverse=True)
    if top_n_words is None:
        return word_list
    assert isinstance(top_n_words, int)
    return word_list[:top_n_words]

def find_best_move(possible_solutions, guesses, rank_threshold_hot=500, rank_threshold_warm=2000):
    if not guesses:
        first_guess_word = 'tree'
        return first_guess_word
    else:
        guesses = dict(sorted(guesses.items(), key=lambda i : i[1]))
        hot = {w: d for w, d in guesses.items() if  d < rank_threshold_hot}
        warm = {w: d for w, d in guesses.items() if d < rank_threshold_warm}

        if hot:
            T = max(min(hot.values()) * 0.5, 20)
        elif warm:
            T = max(min(warm.values()) * 0.5, 100)
            hot = warm
        else:
            return random.choice(sort_based_on_frequency(possible_solutions, 5000))

        ranks = [guesses[w] for w in hot if w in guesses]
        weights = softmax(ranks, T)
        vector = weighted_mean_vector(hot, weights)
        results = model.similar_by_vector(vector, topn=len(guesses)+1)
        candidates = [w for w,_ in results if w not in guesses]
        best_rank = min(guesses.values())
        k = max(2, int(best_rank / 10))
        return random.choice(candidates[:k])

def softmax(ranks, temp):
    v = -np.array(ranks) / temp #temp for regulating exploration/exploitation in unbalanced
    v -= v.max() #so the values stay within 0 and 1
    exp_v = np.exp(v)
    return exp_v / exp_v.sum()

#
def weighted_mean_vector(words, weights):
    if len(words) != len(weights):
        raise IOError('All words should have their corresponding weights')
    vectors = np.array([model[w] for w in words])
    return np.average(vectors, axis=0, weights=weights)


def update_possible_solutions(possible_solutions, guesses):
    best_guess = min(guesses, key=guesses.get)
    best_rank = guesses[best_guess]
    most_similar = model.most_similar(best_guess, topn=len(possible_solutions))
    ratio = best_rank / max_rank_encountered
    cut_off_idx = int((1 - ratio) * max_rank_encountered)
    most_similar = most_similar[:cut_off_idx]
    similar_words = set(w for w,_ in most_similar)
    return [w for w in possible_solutions if w in similar_words]

def update_possible_solutions_v2(possible_solutions, guesses):
    if len(guesses) < 2:
        return possible_solutions
    best_guess = min(guesses, key=guesses.get)
    worst_guess = max(guesses, key=guesses.get)
    # best_sim = model.similarity(best_guess, best_guess)  # 1.0
    filtered =  [w for w in possible_solutions
            if w in model and model.similarity(w, best_guess) > model.similarity(w, worst_guess)]
    if len(filtered) < 100:
        print(f"Warning: only {len(filtered)} candidates left, keeping full list")
        return possible_solutions
    return filtered

def get_lemma_ver(word):
    return nlp(word)[0].lemma_

if __name__ == '__main__':
    with open(f"{BASE_DIR}/vocab/lemma_vocab_filtered.json") as f:
        vocab = json.load(f)
    solve_contexto(800, vocab)