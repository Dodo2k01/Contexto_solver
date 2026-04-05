import json
import os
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


class ContextoSolver:
    def __init__(self, game_id, vocab):
        self.used_words = set()
        self.game_id = game_id
        self.vocab = vocab if isinstance(vocab, list) else list(vocab)
        self.guesses = {}
        self.exploit_word = None
        self.exploit_fails = 0
        self.current_min_dist = len(model.key_to_index)

    def solve_contexto(self):
        illegal_words_tmp = set(load_illegal_words())
        while not 0 in self.guesses.values():
            next_guess = self.find_best_move()
            outcome_guess = self.make_guess(next_guess)
            if outcome_guess is None:
                illegal_words_tmp.add(next_guess)
                illegal_words_tmp.add(get_lemma_ver(next_guess))
                with open(f"{BASE_DIR}/vocab/illegal_contexto_words.json", 'w') as file:
                    json.dump(list(illegal_words_tmp), file)
                self.used_words.update(illegal_words_tmp)
                continue
            outcome_dist = outcome_guess['distance']
            outcome_word = outcome_guess['lemma']
            self.guesses[outcome_word] = outcome_dist
            self.used_words.add(next_guess)
            self.used_words.add(get_lemma_ver(next_guess))
            if outcome_dist < self.current_min_dist:
                self.current_min_dist = outcome_dist
                self.exploit_fails = 0
                self.exploit_word = outcome_word
            else:
                self.exploit_fails += 1

        print(f'Game solved in {len(self.guesses)} tries!')

    def make_guess(self, guess):
        response = r.get(f'{guess_url}/{self.game_id}/{guess}').json()
        print(response)
        print()
        if 'error' in response:
            print(response)
            print()
            return None
        return response

    def find_best_move(self):
        if not self.guesses or self.current_min_dist > 2000:
            first_guess_word = random.choice(sort_based_on_frequency(self.vocab, 5000))
            return first_guess_word

        sorted_guesses = sorted(self.guesses.items(), key=lambda i: i[1])
        if (self.exploit_word is not None) and (self.exploit_fails<=3) and self.current_min_dist < 500:
            candidates_exploit = model.most_similar(self.exploit_word, topn=len(model.key_to_index))
            candidates_exploit = [c for c,_  in candidates_exploit if c not in self.used_words]
            return candidates_exploit[0]
        else:
            best_rank = min(self.guesses.values())
            if best_rank < 50:
                top_k = 2
            elif best_rank < 500:
                top_k = 3
            else:
                top_k = 5
            vector = weighted_mean_vector_v2(sorted_guesses[:top_k])
            results = model.similar_by_vector(vector, topn=len(model.key_to_index))
            candidates = [w for w, _ in results if w not in self.used_words]
            return candidates[0]


def reversed_softmax(ranks):
    ranks = np.array(ranks) + 1
    inv = 1 / ranks
    e = np.exp(inv)
    return e / e.sum()

def weighted_mean_vector_v2(top_k):
    words, ranks = zip(*top_k)
    probs = reversed_softmax(ranks)
    gaps = [v - min(ranks) for v in ranks]
    pos_vec = np.zeros(300)
    pos_w = 0
    neg_vec = np.zeros(300)
    neg_w = 0
    for i in range(len(top_k)):
        if gaps[i] <= 50:
            pos_vec += probs[i] * model[words[i]]
            pos_w += probs[i]
        else:
            neg_vec += probs[i] * model[words[i]]
            neg_w += probs[i]
    if neg_w == 0:
        return pos_vec
    else:
        return pos_vec / pos_w - neg_vec / neg_w

#HELPER METHODS

def sort_based_on_frequency(word_list, top_n_words=None):
    if not isinstance(word_list, list):
        word_list = list(word_list)
    word_list.sort(key=lambda w: word_frequency(w, 'en'), reverse=True)
    if top_n_words is None:
        return word_list
    assert isinstance(top_n_words, int)
    return word_list[:top_n_words]

def get_lemma_ver(word):
    return nlp(word)[0].lemma_

def load_illegal_words():
    if os.path.exists(f"{BASE_DIR}/vocab/illegal_contexto_words.json"):
        with open(f"{BASE_DIR}/vocab/illegal_contexto_words.json") as f:
            illegal_words = json.load(f)
        return illegal_words
    else:
        return set()

# def update_possible_solutions(possible_solutions, guesses):
#     best_guess = min(guesses, key=guesses.get)
#     best_rank = guesses[best_guess]
#     most_similar = model.most_similar(best_guess, topn=len(possible_solutions))
#     ratio = best_rank / max_rank_encountered
#     cut_off_idx = int((1 - ratio) * max_rank_encountered)
#     most_similar = most_similar[:cut_off_idx]
#     similar_words = set(w for w,_ in most_similar)
#     return [w for w in possible_solutions if w in similar_words]
#
# def update_possible_solutions_v2(possible_solutions, guesses):
#     if len(guesses) < 2:
#         return possible_solutions
#     best_guess = min(guesses, key=guesses.get)
#     worst_guess = max(guesses, key=guesses.get)
#     # best_sim = model.similarity(best_guess, best_guess)  # 1.0
#     filtered =  [w for w in possible_solutions
#             if w in model and model.similarity(w, best_guess) > model.similarity(w, worst_guess)]
#     if len(filtered) < 100:
#         print(f"Warning: only {len(filtered)} candidates left, keeping full list")
#         return possible_solutions
#     return filtered

if __name__ == '__main__':
    with open(f"{BASE_DIR}/vocab/lemma_vocab_filtered.json") as f:
        vocab = json.load(f)
    game = ContextoSolver(800, vocab)
    game.solve_contexto()