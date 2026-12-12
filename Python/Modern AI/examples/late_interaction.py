"""Score the same token matches with MaxSim and top-2 mean pooling."""

from math import hypot, isfinite


def cosine(a, b):
    if not a or len(a) != len(b):
        raise ValueError("Vectors must have the same positive dimension.")
    norm_a, norm_b = hypot(*a), hypot(*b)
    if not all(isfinite(norm) and norm > 0 for norm in (norm_a, norm_b)):
        raise ValueError("Cosine similarity needs finite, nonzero vector lengths.")
    return sum((x / norm_a) * (y / norm_b) for x, y in zip(a, b))


def token_scores(query, document, k):
    """Keep the k highest similarities separately for each query token."""
    if not query or type(k) is not int or not 1 <= k <= len(document):
        raise ValueError("Provide query tokens and an integer k from 1 to document length.")
    scores = []
    for token in query:
        matches = sorted((cosine(token, word) for word in document), reverse=True)
        scores.append(sum(matches[:k]) / k)
    return scores


def main():
    # Axis 1 represents "battery", axis 2 "recycling", axis 3 other content.
    query = [(1, 0, 0), (0, 1, 0)]
    documents = {
        "A": [(1, 0, 0), (0, 3, 4), (0, 0, 1), (0, 0, 1)],
        "B": [(3, 0, 3), (2, 0, 3), (0, 3, 3), (0, 2, 3)],
    }
    for k in (1, 2):
        totals = {}
        for label, document in documents.items():
            scores = token_scores(query, document, k)
            totals[label] = sum(scores)
            print(f"k={k} {label}: {scores[0]:.3f} + {scores[1]:.3f} = {totals[label]:.3f}")
        print("Winner:", max(totals, key=totals.get))


if __name__ == "__main__":
    main()
