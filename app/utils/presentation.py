"""Active presentation vocabulary; model label indices remain unchanged."""
PRESENTATION_WORDS = ['BIG', 'BLACK', 'BOOK', 'BORED']

def visible_sign(label):
    return label in PRESENTATION_WORDS or label in list("ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
