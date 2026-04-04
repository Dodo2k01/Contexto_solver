from gensim.models import KeyedVectors

def load_glove():
    model = KeyedVectors.load_word2vec_format('glove.840B.300d.txt', binary=False, no_header=True)
    model.save('glove_840B_300d.kv')

if __name__ == '__main__':
    load_glove()
