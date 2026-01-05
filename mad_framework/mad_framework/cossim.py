from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def find_top_similar_agents(source, agent_responses, top_n=1):
    """
    Find the top N agents whose responses are most similar to the source string using TF-IDF cosine similarity.

    :param source: Source string to compare.
    :param agent_responses: Dictionary of {agent_name: response}.
    :param top_n: Number of top similar agents to return.
    :return: List of tuples [(agent_name, agent_response, similarity_score), ...]
    """
    agents = list(agent_responses.keys())
    responses = list(agent_responses.values())

    all_texts = [source] + responses
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(all_texts)

    similarities = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:]).flatten()
    
    # Get indices of top N similar agents
    top_indices = similarities.argsort()[::-1][:top_n]

    return [(agents[i], responses[i], similarities[i]) for i in top_indices]
