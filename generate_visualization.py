import torch
import numpy as np
from transformers import AutoTokenizer, AutoModel
from sklearn.manifold import TSNE
from collections import Counter, defaultdict
import plotly.graph_objects as go
from tqdm import tqdm
from data_compilation import get_data
from snownlp import SnowNLP
import csv
import matplotlib
from matplotlib import pyplot as pyplt
from cmap import Colormap
# for having chinese text in plot titles
matplotlib.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'SimHei', 'STHeiti', 'Microsoft YaHei']
matplotlib.rcParams['axes.unicode_minus'] = False

cm = Colormap('colorbrewer:Pastel1')

# ============================================================================
# 1. DATA PREPARATION
# ============================================================================
han_texts, han_raw_texts, han_authors, han_titles = get_data('曹操诗集_cao cao poetry collection', 'han')
tang_texts, tang_raw_texts, tang_authors, tang_titles = get_data('唐诗三百首_tang poetry collection', 'tang')
song_texts, song_raw_texts, song_authors, song_titles = get_data('宋词三百首_song ci collection', 'song')
yuan_texts, yuan_raw_texts, yuan_authors, yuan_titles = get_data('元曲_yuan song (qu) collection', 'yuan')
qing_texts, qing_raw_texts, qing_authors, qing_titles = get_data('纳兰性德诗集_na lan xing de poetry collection', 'qing')

corpus = {
    'Han': han_texts,
    'Tang': tang_texts,
    'Song': song_texts,
    'Yuan': yuan_texts,
    'Qing': qing_texts,
}

# Load a BERT model specifically trained for Classical Chinese
print("Loading BERT ancient chinese model...")
tokenizer = AutoTokenizer.from_pretrained("Jihuai/bert-ancient-chinese")
model = AutoModel.from_pretrained("Jihuai/bert-ancient-chinese")
model.eval()

# ============================================================================
# 2. FREQUENCY ANALYSIS - Get top 500 chars across all dynasties
# ============================================================================

all_chars = "".join(han_texts + tang_texts + song_texts + yuan_texts + qing_texts)
def get_character_frequency(all_chars):
    """Extract character frequencies from all poems in the corpus"""
    
    char_freq = Counter(all_chars)

    # Get top 500 most frequent characters
    top_chars = [char for char, _ in char_freq.most_common(500)]
    return top_chars, char_freq

top_500_chars, global_freq = get_character_frequency(all_chars)

# ============================================================================
# 3. EMBEDDINGS - Calculate character embeddings (same for all dynasties)
# ============================================================================

def get_char_embedding(char):
    """Get BERT embedding for a single character"""
    inputs = tokenizer(char, return_tensors='pt')
    with torch.no_grad():
        outputs = model(**inputs)
        # Mean pooling over sequence length
        embedding = outputs.last_hidden_state.mean(dim=1).squeeze().numpy()
    return embedding

char_embeddings = {}
for char in tqdm(top_500_chars):
    char_embeddings[char] = get_char_embedding(char)

# ============================================================================
# 4. DIMENSIONALITY REDUCTION - t-SNE to 3D (same positions for all dynasties)
# ============================================================================

embedding_matrix = np.array([char_embeddings[char] for char in top_500_chars])
tsne = TSNE(n_components=3, random_state=42, perplexity=30)
embeddings_3d = tsne.fit_transform(embedding_matrix)

# Create mapping from char to 3D position
char_to_3d = {char: embeddings_3d[i] for i, char in enumerate(top_500_chars)}

# ============================================================================
# 5. DYNASTY-SPECIFIC ANALYSIS
# ============================================================================

def analyze_dynasty(poems, raw_poems):
    """
    Analyze a single dynasty:
    - Calculate sentiment scores for each character (average across poems containing char)
    - Calculate normalized frequencies of each character
    - Calculate co-occurrence frequencies (with all other characters)
    """
    
    # Calculate poem sentiments using sentiment model
    poem_sentiments = [SnowNLP(poem).sentiments for poem in poems] # 0 = negative, 1 = positive.
    
    # Track which poems contain which chars
    char_to_poems = defaultdict(list) # key = char, value = list of strings (poems) with the char
    char_freq_dynasty = Counter()
    
    for i, (poem, raw_poem) in enumerate(zip(poems, raw_poems)):
        chars = list(poem)
        char_freq_dynasty.update(chars)
        
        # Track chars in this poem
        unique_chars = set(chars)
        for char in unique_chars:
            if char in top_500_chars:
                char_to_poems[char].append({
                    'poem': poem,
                    'raw_poem': raw_poem,
                    'sentiment': poem_sentiments[i],
                    'index': i
                })
    
    # Calculate average sentiment for each char
    char_sentiments = {}
    for char in top_500_chars:
        if char in char_to_poems and len(char_to_poems[char]) > 0:
            avg_sentiment = np.mean([p['sentiment'] for p in char_to_poems[char]])
            char_sentiments[char] = avg_sentiment
        else:
            char_sentiments[char] = 0.5  # Neutral if char doesn't appear
    
    # Calculate relative frequencies (compared to total char frequency in all dynasty poems)
    total_chars = sum(char_freq_dynasty.values())
    char_rel_freq = {char: char_freq_dynasty[char] / total_chars if char in char_freq_dynasty else 0.0 for char in top_500_chars}
    
    # Calculate co-occurrence matrix
    cooccurrence = defaultdict(lambda: defaultdict(int))
    for poem in poems:
        chars = list(set(poem))  # unique chars in poem
        top_chars = [c for c in chars if c in top_500_chars]
        for i, char1 in enumerate(top_chars):
            for char2 in top_chars[i+1:]:
                cooccurrence[char1][char2] += 1
                cooccurrence[char2][char1] += 1
    
    # Find most frequent co-occurrence for each char
    char_top_cooccur = {}
    for char in top_500_chars:
        if char in cooccurrence and len(cooccurrence[char]) > 0:
            top_cooccur = max(cooccurrence[char].items(), key=lambda x: x[1])
            char_top_cooccur[char] = top_cooccur[0]
        else:
            char_top_cooccur[char] = None
    
    return {
        'sentiments': char_sentiments,
        'frequencies': char_rel_freq,
        'cooccurrence': cooccurrence,
        'char_to_poems': char_to_poems,
        'top_cooccur': char_top_cooccur
    }

# Analyze each dynasty
dynasty_data = {}
raw_corpus = {
    'Han': han_raw_texts,
    'Tang': tang_raw_texts,
    'Song': song_raw_texts,
    'Yuan': yuan_raw_texts,
    'Qing': qing_raw_texts,
}
for dynasty_name, poems in corpus.items():
    dynasty_data[dynasty_name] = analyze_dynasty(poems, raw_corpus[dynasty_name])

# Find which dynasty each word appears most in
char_most_frequent_dynasty = {}
for char in top_500_chars:
    dynasty_freqs = {d: dynasty_data[d]['frequencies'][char] 
                     for d in corpus.keys()}
    char_most_frequent_dynasty[char] = max(dynasty_freqs.items(), key=lambda x: x[1])[0]

# ============================================================================
# 6. Write top 5 edges (char pairs) of each dynasty to a file
# ============================================================================

with open('top_5_edges_by_dynasty.txt', 'w', encoding='utf-8') as f:
    # loop through all dynasties
    for dynasty_name in corpus.keys():
        data = dynasty_data[dynasty_name]
        cooccurrence = data['cooccurrence']
        
        # Get all edges
        all_edges = [(w1, w2, c) for w1 in top_500_chars if w1 in cooccurrence
                     for w2, c in cooccurrence[w1].items() if w2 in top_500_chars and w1 < w2]
        
        # Get top 5
        top_edges = sorted(all_edges, key=lambda x: x[2], reverse=True)[:5]
        
        f.write(f"\n{dynasty_name}\n")
        f.write("-" * 60 + "\n")
        for i, (w1, w2, count) in enumerate(top_edges, 1):
            f.write(f"{i:3d}. {w1} <--> {w2} (count: {count})\n")

# ============================================================================
# 7. Write top 5 chars per dynasty to a file
# ============================================================================
with open('top_5_chars_per_dynasty.txt', 'w', encoding='utf-8') as f:
    for dynasty_name in corpus.keys():
        data = dynasty_data[dynasty_name]
        
        # Get all chars with their frequencies for this dynasty
        char_freq_pairs = [(char, data['frequencies'][char]) for char in top_500_chars]
        
        # Sort by frequency in descending order
        char_freq_pairs.sort(key=lambda x: x[1], reverse=True)
        
        # Extract top 5
        top_5 = char_freq_pairs[:5]
        
        # Write to file
        f.write(f"{dynasty_name}\n")
        f.write("-" * 50 + "\n")
        for i, (char, freq) in enumerate(top_5, 1):
            f.write(f"{i}. {char} (frequency: {freq:.6f})\n")

# ============================================================================
# 7. Analyze sentiment scores of top 5 most occurring characters in corpus
# ============================================================================
def analyze_top_5_chars_sentiments():
    """
    Find the 5 chars with highest sum of relative frequencies across all dynasties,
    then get their sentiment scores in each dynasty.
    """
    # Calculate total frequency for each char across all dynasties
    char_total_freq = {}
    for char in top_500_chars:
        total_freq = sum(dynasty_data[d]['frequencies'][char] for d in corpus.keys())
        char_total_freq[char] = total_freq
    
    # Get top 5 chars by total sum frequency across all dynasties
    top_5_chars = sorted(char_total_freq.items(), key=lambda x: x[1], reverse=True)[:5]
    
    # write to file
    with open('top_5_chars_sentiment_analysis.txt', 'w', encoding='utf-8') as f:
        f.write("Top 5 chars by Total Frequency Across All Dynasties\n")
        f.write("=" * 60 + "\n\n")
        
        for rank, (char, total_freq) in enumerate(top_5_chars, 1):
            f.write(f"{rank}. char: {char} (Total Frequency: {total_freq:.6f})\n")
            f.write("-" * 60 + "\n")
            
            for dynasty_name in corpus.keys():
                sentiment = dynasty_data[dynasty_name]['sentiments'][char]
                frequency = dynasty_data[dynasty_name]['frequencies'][char]
                f.write(f"  {dynasty_name:6s}: Sentiment={sentiment:.4f}, Frequency={frequency:.6f}\n")
            
            f.write("\n")
    
    return top_5_chars


# Analyze top five chars' sentiment scores over dynasties, written to file
top_5_chars_data = analyze_top_5_chars_sentiments()

def create_sentiment_bar_charts():
    """Create matplotlib bar charts for top 5 chars' sentiments across dynasties"""
    
    # Get top 5 chars by total frequency
    char_total_freq = {}
    for char in top_500_chars:
        total_freq = sum(dynasty_data[d]['frequencies'][char] for d in corpus.keys())
        char_total_freq[char] = total_freq
    
    top_5_chars = sorted(char_total_freq.items(), key=lambda x: x[1], reverse=True)[:5]
    
    # Create one chart per char
    dynasties = list(corpus.keys())
    
    for char, total_freq in top_5_chars:
        sentiments = [dynasty_data[d]['sentiments'][char] for d in dynasties]
        
        pyplt.figure(figsize=(10, 6))
        pyplt.bar(dynasties, sentiments, color=cm(range(len(dynasties))))
        pyplt.xlabel('Dynasty')
        pyplt.ylabel('Sentiment Score')
        pyplt.title(f"Sentiment for '{char}' across dynasties (Total Freq: {total_freq:.6f})")
        pyplt.ylim(0, 1)
        
        # Add value labels on bars
        for i, (_, sentiment) in enumerate(zip(dynasties, sentiments)):
            pyplt.text(i, sentiment + 0.02, f'{sentiment:.3f}', ha='center')
        
        pyplt.tight_layout()
        pyplt.savefig(f"sentiment_{char}.png")

create_sentiment_bar_charts() # track sentiment scores for top 5 chars over dynasties

# ============================================================================
# 6. CREATE PLOTLY VISUALIZATION WITH ANIMATION
# ============================================================================
def create_animated_plot(dynasty_data, char_to_3d, top_500_chars, corpus):
    """Create animated 3D scatter plot with slider for dynasties"""

    # get relative size of each point
    def get_sizes(frequencies, min_size=5, max_size=25):
        max_freq = max(frequencies)
        return [min_size + (f / max_freq) * (max_size - min_size) for f in frequencies]

    def format_example_poem(poems_with_char, max_lines=5, line_length=30, max_chars=150):
        if not poems_with_char:
            return None
        raw_poem = poems_with_char[0]['raw_poem']
        lines = [raw_poem[i:i+line_length] for i in range(0, len(raw_poem), line_length)]
        example_poem = '<br>' + '<br>'.join(lines[:max_lines])
        if len(raw_poem) > max_chars:
            example_poem += '...'
        return example_poem

    def create_hover_text(char, data):
        example_poem = format_example_poem(data['char_to_poems'][char])
        hover_text = (
            f"<b>char:</b> {char}<br>"
            f"<b>Average Sentiment of Poems with {char}:</b> {data['sentiments'][char]:.3f}<br>"
            f"<b>Frequency:</b> {data['frequencies'][char]:.6f}<br>"
            f"<b>Occurs most frequently in:</b> {char_most_frequent_dynasty[char]}"
        )

        # these may not appear if values are None
        if data['top_cooccur'][char]:
            hover_text += f"<br><b>Most often appears with:</b> {data['top_cooccur'][char]}"
        if example_poem:
            hover_text += f"<br><b>Example poem:</b> {example_poem}"
        return hover_text

    def create_connecting_lines(data):
        cooccurrence = data['cooccurrence']
        all_edges = [(w1, w2, c) for w1 in top_500_chars if w1 in cooccurrence
                     for w2, c in cooccurrence[w1].items() if w2 in top_500_chars and w1 < w2]
        
        # only plot the top 100 edges for not cluttering the visualization
        top_edges = sorted(all_edges, key=lambda x: x[2], reverse=True)[:100]
        edge_x, edge_y, edge_z = [], [], []
        for w1, w2, _ in top_edges:
            pos1, pos2 = char_to_3d[w1], char_to_3d[w2]
            edge_x.extend([pos1[0], pos2[0], None])
            edge_y.extend([pos1[1], pos2[1], None])
            edge_z.extend([pos1[2], pos2[2], None])
        return go.Scatter3d(
            x=edge_x, y=edge_y, z=edge_z,
            mode='lines',
            line=dict(color='rgba(25,55,95,0.4)', width=2),
            hoverinfo='none',
            showlegend=False
        )

    def create_scatter_trace(data, dynasty_name):
        x = [char_to_3d[w][0] for w in top_500_chars]
        y = [char_to_3d[w][1] for w in top_500_chars]
        z = [char_to_3d[w][2] for w in top_500_chars]
        sentiments = [data['sentiments'][w] for w in top_500_chars]
        sizes = get_sizes([data['frequencies'][w] for w in top_500_chars])
        hover_texts = [create_hover_text(w, data) for w in top_500_chars]
        return go.Scatter3d(
            x=x, y=y, z=z,
            mode='markers',
            marker=dict(
                size=sizes,
                color=sentiments,
                colorscale='RdBu_r',
                cmin=0,
                cmax=1,
                colorbar=dict(title="Sentiment<br>(Red=Positive<br>Blue=Negative)"),
                line=dict(color='darkgray', width=0.5),
                opacity=0.9,
                showscale=True
            ),
            text=top_500_chars,
            hovertext=hover_texts,
            hoverinfo='text',
            name=dynasty_name,
            showlegend=False
        )

    frames = []
    dynasties = list(corpus.keys())

    for dynasty_name in dynasties:
        data = dynasty_data[dynasty_name]
        scatter = create_scatter_trace(data, dynasty_name)
        edge_trace = create_connecting_lines(data)
        frames.append(go.Frame(data=[edge_trace, scatter],
                               name=dynasty_name,
                               layout=go.Layout(title_text=f"Dynasty: {dynasty_name}")))

    # Initial figure uses first dynasty
    initial_dynasty = dynasties[0]
    fig = go.Figure(
        data=[create_connecting_lines(dynasty_data[initial_dynasty]),
              create_scatter_trace(dynasty_data[initial_dynasty], initial_dynasty)],
        layout=go.Layout(
            title=f"Classical Chinese Poetry Analysis - Dynasty: {initial_dynasty}",
            scene=dict(
                xaxis=dict(title='t-SNE 1', showgrid=False),
                yaxis=dict(title='t-SNE 2', showgrid=False),
                zaxis=dict(title='t-SNE 3', showgrid=False)
            ),
            updatemenus=[dict(
                type='buttons',
                showactive=False,
                buttons=[dict(label='Play',
                              method='animate',
                              args=[None, dict(frame=dict(duration=1500, redraw=True),
                                               fromcurrent=True)])]
            )],
            sliders=[dict(
                active=0,
                steps=[dict(
                    method='animate',
                    args=[[f.name], dict(mode='immediate', frame=dict(duration=1500, redraw=True),
                                         transition=dict(duration=500))],
                    label=f.name
                ) for f in frames]
            )]
        ),
        frames=frames
    )

    return fig

# Create and show the plot
fig = create_animated_plot(dynasty_data, char_to_3d, top_500_chars, corpus)
fig.write_html("classical_chinese_poetry_analysis.html")

# show visualization in browser
fig.show()