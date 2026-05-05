#!/usr/bin/env python3
"""
Embedding Similarity Analysis for SKOS Mappings

This script:
1. Creates embeddings for all concepts in filtered_edge_list.tsv using a German language model
2. Calculates similarity scores for all mappings
3. Creates a TSV with original data + similarity scores
4. Calculates average similarity scores by mapping type
5. Analyzes if similarity scores match expected SKOS degree ranges for each mapping type
6. Focuses on closeMatch, exactMatch, and relatedMatch mappings
"""

import csv
import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import time
import sys

# Configuration
DATA_DIR = Path("data")
EMBEDDING_MODEL = "paraphrase-multilingual-mpnet-base-v2"  # Good multilingual model that works well for German
EMBEDDING_FILE = DATA_DIR / "concept_embeddings.json"
SIMILARITY_FILE = DATA_DIR / "mappings_with_similarity.tsv"
STATS_FILE = DATA_DIR / "similarity_stats.json"

# Mapping types to focus on
FOCUS_MAPPING_TYPES = {"closeMatch", "exactMatch", "relatedMatch"}

# Expected similarity ranges for each mapping type (Minimal SKOS Degrees)
EXPECTED_SIMILARITY_RANGES = {
    "exactMatch": {"min": 0.95, "max": 1.0},    # d(skos:exactMatch) = 1.0
    "closeMatch": {"min": 0.89, "max": 0.99},   # d(skos:closeMatch) ≈ 0.94
    "relatedMatch": {"min": 0.44, "max": 0.54}  # d(skos:relatedMatch) ≈ 0.49
}

def load_filtered_mappings():
    """Load filtered edge list with German prefLabels."""
    print("Loading filtered mappings...")
    filtered_file = DATA_DIR / "filtered_edge_list.tsv"

    if not filtered_file.exists():
        raise FileNotFoundError(f"Filtered edge list not found: {filtered_file}")

    mappings = []
    with open(filtered_file, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            mappings.append(row)

    print(f"  Loaded {len(mappings)} mappings")
    return mappings

def get_unique_concepts(mappings):
    """Extract unique concepts from mappings."""
    concepts = set()

    for mapping in mappings:
        from_uri = mapping["from_uri"]
        to_uri = mapping["to_uri"]
        from_label = mapping["from_prefLabel_de"]
        to_label = mapping["to_prefLabel_de"]

        if from_uri and from_label:
            concepts.add((from_uri, from_label))
        if to_uri and to_label:
            concepts.add((to_uri, to_label))

    print(f"  Found {len(concepts)} unique concepts")
    return list(concepts)

def create_embeddings(concepts, batch_size=32):
    """
    Create embeddings for concepts using batch processing.
    Uses a multilingual model that works well for German.
    """
    print("Creating embeddings...")
    print(f"  Using model: {EMBEDDING_MODEL}")
    print(f"  Batch size: {batch_size}")

    # Load the model
    model = SentenceTransformer(EMBEDDING_MODEL)

    # Prepare texts for batch processing
    texts = [label for _, label in concepts]
    uris = [uri for uri, _ in concepts]

    # Process in batches
    embeddings = {}
    total_batches = (len(texts) + batch_size - 1) // batch_size

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        batch_uris = uris[i:i + batch_size]

        print(f"  Processing batch {i//batch_size + 1}/{total_batches}...", end=" ")

        # Create embeddings for this batch
        batch_embeddings = model.encode(batch_texts, show_progress_bar=False)

        # Store embeddings
        for uri, embedding in zip(batch_uris, batch_embeddings):
            embeddings[uri] = embedding.tolist()  # Convert to list for JSON serialization

        print("Done")

    return embeddings

def save_embeddings(embeddings):
    """Save embeddings to JSON file."""
    print(f"Saving embeddings to {EMBEDDING_FILE}...")
    with open(EMBEDDING_FILE, "w", encoding="utf-8") as f:
        json.dump(embeddings, f, ensure_ascii=False, indent=2)
    print(f"  Saved {len(embeddings)} concept embeddings")

def load_embeddings():
    """Load embeddings from JSON file if available."""
    if EMBEDDING_FILE.exists():
        print(f"Loading embeddings from {EMBEDDING_FILE}...")
        with open(EMBEDDING_FILE, "r", encoding="utf-8") as f:
            embeddings = json.load(f)
        print(f"  Loaded {len(embeddings)} concept embeddings")
        return embeddings
    return None

def calculate_similarities(mappings, embeddings):
    """Calculate similarity scores for all mappings."""
    print("Calculating similarity scores...")

    results = []
    valid_count = 0
    missing_count = 0

    for mapping in mappings:
        from_uri = mapping["from_uri"]
        to_uri = mapping["to_uri"]
        mapping_type = mapping["mapping_type"]

        # Skip if not in focus mapping types
        if mapping_type not in FOCUS_MAPPING_TYPES:
            continue

        # Get embeddings
        from_embedding = embeddings.get(from_uri)
        to_embedding = embeddings.get(to_uri)

        if from_embedding is None or to_embedding is None:
            missing_count += 1
            continue

        # Calculate cosine similarity
        from_embedding_array = np.array(from_embedding).reshape(1, -1)
        to_embedding_array = np.array(to_embedding).reshape(1, -1)
        similarity = cosine_similarity(from_embedding_array, to_embedding_array)[0][0]

        # Add similarity to mapping
        result = mapping.copy()
        result["similarity_score"] = f"{similarity:.4f}"
        results.append(result)
        valid_count += 1

    print(f"  Calculated similarities for {valid_count} mappings")
    if missing_count > 0:
        print(f"  Skipped {missing_count} mappings due to missing embeddings")

    return results

def save_similarity_results(results):
    """Save mappings with similarity scores to TSV."""
    print(f"Saving similarity results to {SIMILARITY_FILE}...")

    if not results:
        print("  No results to save")
        return

    # Get all field names (original + similarity)
    fieldnames = list(results[0].keys())

    with open(SIMILARITY_FILE, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(results)

    print(f"  Saved {len(results)} mappings with similarity scores")

def calculate_statistics(results):
    """Calculate average similarity scores by mapping type."""
    print("Calculating statistics...")

    if not results:
        print("  No results for statistics")
        return None

    # Group by mapping type
    by_type = defaultdict(list)

    for result in results:
        mapping_type = result["mapping_type"]
        similarity = float(result["similarity_score"])
        by_type[mapping_type].append(similarity)

    # Calculate statistics
    stats = {}
    for mapping_type, scores in by_type.items():
        stats[mapping_type] = {
            "count": len(scores),
            "average": f"{np.mean(scores):.4f}",
            "min": f"{np.min(scores):.4f}",
            "max": f"{np.max(scores):.4f}",
            "std": f"{np.std(scores):.4f}"
        }

    # Save statistics
    with open(STATS_FILE, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"  Calculated statistics for {len(stats)} mapping types")
    return stats

def print_statistics(stats):
    """Print statistics in a readable format."""
    print("\n=== Similarity Statistics ===")
    print("Focus: closeMatch, exactMatch, relatedMatch mappings")
    print()

    for mapping_type, values in stats.items():
        print(f"{mapping_type}:")
        print(f"  Count: {values['count']}")
        print(f"  Average similarity: {values['average']}")
        print(f"  Range: {values['min']} - {values['max']}")
        print(f"  Standard deviation: {values['std']}")
        print()

def analyze_mapping_type_consistency(results):
    """
    Analyze if similarity scores match expected ranges for each mapping type.
    Based on Minimal SKOS Degrees:
    - exactMatch: 1.0
    - closeMatch: ≈ 0.94
    - relatedMatch: ≈ 0.49
    """
    print("\n=== Mapping Type Consistency Analysis ===")
    print("Checking if similarity scores match expected SKOS degree ranges...")
    print()

    if not results:
        print("  No results for consistency analysis")
        return None

    # Initialize analysis results
    consistency_analysis = {}

    for mapping_type in FOCUS_MAPPING_TYPES:
        expected_range = EXPECTED_SIMILARITY_RANGES[mapping_type]
        print(f"{mapping_type} (expected: {expected_range['min']:.2f} - {expected_range['max']:.2f}):")

        # Filter results for this mapping type
        type_results = [r for r in results if r["mapping_type"] == mapping_type]
        if not type_results:
            print(f"  No {mapping_type} mappings found")
            continue

        # Count mappings within expected range
        within_range = 0
        below_range = 0
        above_range = 0
        total = len(type_results)

        for result in type_results:
            similarity = float(result["similarity_score"])
            if similarity >= expected_range["min"] and similarity <= expected_range["max"]:
                within_range += 1
            elif similarity < expected_range["min"]:
                below_range += 1
            else:
                above_range += 1

        # Calculate percentages
        within_pct = (within_range / total) * 100 if total > 0 else 0
        below_pct = (below_range / total) * 100 if total > 0 else 0
        above_pct = (above_range / total) * 100 if total > 0 else 0

        print(f"  Total mappings: {total}")
        print(f"  Within expected range: {within_range} ({within_pct:.1f}%)")
        print(f"  Below expected range: {below_range} ({below_pct:.1f}%)")
        print(f"  Above expected range: {above_range} ({above_pct:.1f}%)")

        # Store results
        consistency_analysis[mapping_type] = {
            "total": total,
            "within_range": within_range,
            "within_pct": f"{within_pct:.1f}",
            "below_range": below_range,
            "below_pct": f"{below_pct:.1f}",
            "above_range": above_range,
            "above_pct": f"{above_pct:.1f}",
            "expected_min": expected_range["min"],
            "expected_max": expected_range["max"]
        }

        print()

    # Save consistency analysis
    consistency_file = DATA_DIR / "mapping_consistency_analysis.json"
    with open(consistency_file, "w", encoding="utf-8") as f:
        json.dump(consistency_analysis, f, ensure_ascii=False, indent=2)

    print(f"  Saved mapping consistency analysis to {consistency_file}")
    return consistency_analysis

def main():
    """Main workflow."""
    print("=== Embedding Similarity Analysis ===")
    print(f"Model: {EMBEDDING_MODEL}")
    print(f"Data directory: {DATA_DIR}")
    print()

    try:
        # Load data
        mappings = load_filtered_mappings()

        # Filter to focus mapping types
        focus_mappings = [m for m in mappings if m["mapping_type"] in FOCUS_MAPPING_TYPES]
        print(f"Focused on {len(focus_mappings)} mappings of types: {FOCUS_MAPPING_TYPES}")

        # Get unique concepts
        concepts = get_unique_concepts(focus_mappings)

        # Check if we already have embeddings
        embeddings = load_embeddings()

        if embeddings is None or len(embeddings) != len(concepts):
            print("Creating new embeddings...")
            embeddings = create_embeddings(concepts)
            save_embeddings(embeddings)
        else:
            print("Using existing embeddings")

        # Calculate similarities
        similarity_results = calculate_similarities(focus_mappings, embeddings)

        # Save results
        save_similarity_results(similarity_results)

        # Calculate and display statistics
        stats = calculate_statistics(similarity_results)
        if stats:
            print_statistics(stats)

        # Perform mapping type consistency analysis
        consistency_results = analyze_mapping_type_consistency(similarity_results)

        print("=== Analysis Complete ===")

    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        return 1

    return 0

if __name__ == "__main__":
    # Check if sentence-transformers is installed
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Error: sentence-transformers library not found.")
        print("Please install it with: pip install sentence-transformers")
        sys.exit(1)

    sys.exit(main())