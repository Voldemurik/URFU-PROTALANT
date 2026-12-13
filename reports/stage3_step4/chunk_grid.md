# Результаты эксперимента

```json
{
  "created_at": 1797158372.6080813,
  "documents": "data/sample_docs",
  "dataset": "data/eval/sample_qa.jsonl",
  "embedding_model": "qwen3-embedding:0.6b",
  "candidates": 20,
  "note": "Документная разметка; однодокументные наборы не различают качество фрагментов.",
  "best": {
    "chunk_size": 1200,
    "chunk_overlap": 150,
    "top_k": 3,
    "chunks": 23,
    "indexing_s": 275.5325253000483,
    "mean_query_ms": 1784.067736345936,
    "samples": 11,
    "recall": 1.0,
    "hit_rate": 1.0,
    "mrr": 1.0
  },
  "results": [
    {
      "chunk_size": 400,
      "chunk_overlap": 150,
      "top_k": 1,
      "chunks": 41,
      "indexing_s": 322.4850135999732,
      "mean_query_ms": 1796.3369908975437,
      "samples": 11,
      "recall": 0.9545454545454546,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 400,
      "chunk_overlap": 150,
      "top_k": 3,
      "chunks": 41,
      "indexing_s": 322.4850135999732,
      "mean_query_ms": 1811.8788999907504,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 400,
      "chunk_overlap": 150,
      "top_k": 5,
      "chunks": 41,
      "indexing_s": 322.4850135999732,
      "mean_query_ms": 1792.927036358213,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 700,
      "chunk_overlap": 150,
      "top_k": 1,
      "chunks": 26,
      "indexing_s": 281.82575079996604,
      "mean_query_ms": 1787.7339818091555,
      "samples": 11,
      "recall": 0.9545454545454546,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 700,
      "chunk_overlap": 150,
      "top_k": 3,
      "chunks": 26,
      "indexing_s": 281.82575079996604,
      "mean_query_ms": 1807.5450090903112,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 700,
      "chunk_overlap": 150,
      "top_k": 5,
      "chunks": 26,
      "indexing_s": 281.82575079996604,
      "mean_query_ms": 1802.8319272403182,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 900,
      "chunk_overlap": 150,
      "top_k": 1,
      "chunks": 25,
      "indexing_s": 276.07594839995727,
      "mean_query_ms": 1766.701227265664,
      "samples": 11,
      "recall": 0.9545454545454546,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 900,
      "chunk_overlap": 150,
      "top_k": 3,
      "chunks": 25,
      "indexing_s": 276.07594839995727,
      "mean_query_ms": 1767.3399363623255,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 900,
      "chunk_overlap": 150,
      "top_k": 5,
      "chunks": 25,
      "indexing_s": 276.07594839995727,
      "mean_query_ms": 1783.413954523646,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 1200,
      "chunk_overlap": 150,
      "top_k": 1,
      "chunks": 23,
      "indexing_s": 275.5325253000483,
      "mean_query_ms": 1774.2627090880308,
      "samples": 11,
      "recall": 0.9545454545454546,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 1200,
      "chunk_overlap": 150,
      "top_k": 3,
      "chunks": 23,
      "indexing_s": 275.5325253000483,
      "mean_query_ms": 1784.067736345936,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    },
    {
      "chunk_size": 1200,
      "chunk_overlap": 150,
      "top_k": 5,
      "chunks": 23,
      "indexing_s": 275.5325253000483,
      "mean_query_ms": 1769.0585272873498,
      "samples": 11,
      "recall": 1.0,
      "hit_rate": 1.0,
      "mrr": 1.0
    }
  ]
}
```
