import os

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import PCA
import pandas as pd
import seaborn as sns
import re
import plotly.express as px
import plotly.graph_objs as go

import matplotlib.pyplot as plt
from hanziconv import HanziConv

import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42

def chunkify(text, length=10000):
    loops = len(text)//length
    chunks = []
    for i in range(loops + 1):
        chunks.append(text[i*length:(i+1)*length])
    return chunks

# clean special characters
def clean(text):
    text = re.sub(r'[a-zA-Z0-9\s。，、「」！《》？（(）)・；［ ］：/"]', '', text)

    text = HanziConv.toSimplified(text)

    return text

color_dictionary = {"词集(ci ji)":"magenta", "诗集(shi ji)":"#000000", "诗歌(shi ge)":"cyan", "书(shu)":"green"}


#------GETTING METADATA ------------#

dynasty_map = { 'han': '汉朝'}

def get_data(fname, dynasty):
    # get metadata
    texts = []
    authors = []
    titles = []
    raw_texts = []

    df = pd.read_json(f'corpus/{fname}.json')
    
    # tag by dynasty
    df['dynasty'] = dynasty

    # Han dynasty edge case
    if fname =='曹操诗集_cao cao poetry collection':
        df['author'] = '曹操'
    elif fname == '宋词三百首_song ci collection':
        df['title'] = df['rhythmic'] # use the rhythm structure instead to tag bc of missing title

    df['dynasty'] = df['dynasty'].map(dynasty_map)

    for _, row in df.iterrows():
        texts.append( clean( row['title']+" "+ ''.join(row['paragraphs'])))  # only content
        raw_poem = []
        for p in row['paragraphs']:
            # Add a comma only if it doesn't end with '。'
            if not p.endswith('。'):
                p += ','
            raw_poem.append(HanziConv.toSimplified(p))
        raw_texts.append('\n'.join(raw_poem))  # join without extra commas
        authors.append(row['author'])
        titles.append(row['title'])
            
    return texts, raw_texts, authors, titles





