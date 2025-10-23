from flask import Flask, jsonify, request
from flask_cors import CORS
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)
CORS(app) # Mengizinkan komunikasi dari frontend

def load_and_prepare_data(filepath):
    df = pd.read_csv(filepath)
    df['title'] = df['title'].fillna('')
    df['description'] = df['description'].fillna('Deskripsi tidak tersedia.')
    df['imageUrl'] = df['imageUrl'].fillna('')
    df['address'] = df['address'].fillna('Alamat tidak tersedia.')
    df['totalScore'] = df['totalScore'].fillna(0)
    category_cols = [col for col in df.columns if 'categories/' in col]
    df['categories_combined'] = df[category_cols].apply(lambda row: ' '.join(row.dropna().astype(str)), axis=1)
    df['soup'] = df['title'] + ' ' + df['description'] + ' ' + df['categories_combined']
    df.dropna(subset=['title'], inplace=True)
    df = df[df['title'] != '']
    df.reset_index(drop=True, inplace=True)
    return df

def calculate_similarity(df):
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['soup'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    return cosine_sim, indices

df = load_and_prepare_data('dataset_wisata_kota_bogor.csv')
cosine_sim, indices = calculate_similarity(df)
output_columns = ['title', 'imageUrl', 'description', 'address', 'totalScore']

@app.route('/wisata', methods=['GET'])
def get_all_wisata():
    all_wisata = df[output_columns].to_dict(orient='records')
    return jsonify(all_wisata)

@app.route('/recommend', methods=['GET'])
def recommend():
    title = request.args.get('title')
    if not title or title not in indices:
        return jsonify({"error": "Judul tidak valid atau tidak ditemukan"}), 404
    idx = indices[title]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)[1:11]
    wisata_indices = [i[0] for i in sim_scores]
    recommendations_df = df.iloc[wisata_indices].sort_values(by='totalScore', ascending=False)
    recommendations_json = recommendations_df[output_columns].to_dict(orient='records')
    return jsonify(recommendations_json)

if __name__ == '__main__':
    app.run(port=5001, debug=True)