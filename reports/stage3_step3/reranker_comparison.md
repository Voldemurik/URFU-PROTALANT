# Результаты эксперимента

```json
{
  "created_at": 1797165985.931455,
  "documents": "data/sample_docs",
  "dataset": "data/eval/bm25_morphology_qa.jsonl",
  "embedding_model": "qwen3-embedding:0.6b",
  "reranker_model": "BAAI/bge-reranker-v2-m3",
  "top_k": 5,
  "candidates": 20,
  "reranker_candidates": 5,
  "chunks": 25,
  "baseline": {
    "samples": 30,
    "recall": 1.0,
    "hit_rate": 1.0,
    "mrr": 0.9666666666666667,
    "chunk_recall": 1.0,
    "chunk_hit_rate": 1.0,
    "chunk_mrr": 0.9233333333333333
  },
  "reranked": {
    "samples": 30,
    "recall": 1.0,
    "hit_rate": 1.0,
    "mrr": 0.9833333333333333,
    "chunk_recall": 1.0,
    "chunk_hit_rate": 1.0,
    "chunk_mrr": 0.9666666666666667,
    "latency_s": 30.411231630004476
  },
  "mean_reranked_query_s": 30.411231630004476,
  "results": [
    {
      "id": "m01a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 72.85255219996907
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#5",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m01b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 36.06236970005557
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#5",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "plk200_reglament_obsluzhivaniya.md#0"
      ]
    },
    {
      "id": "m02a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 24.108071899972856
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "fs400_rukovodstvo_po_ekspluatacii.md#0",
        "plk200_reglament_obsluzhivaniya.md#0"
      ]
    },
    {
      "id": "m02b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 0.5,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.5
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 23.985974900075234
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "fs400_rukovodstvo_po_ekspluatacii.md#1",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m03a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 33.34011350001674
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#4"
      ]
    },
    {
      "id": "m03b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 34.390935999923386
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "plk200_reglament_obsluzhivaniya.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m04a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 25.229278599959798
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#4"
      ]
    },
    {
      "id": "m04b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 32.785435300087556
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "plk200_reglament_obsluzhivaniya.md#5",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m05a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 24.92309659998864
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#8",
        "fs400_rukovodstvo_po_ekspluatacii.md#3",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#1",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m05b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.2
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 31.429531499976292
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#8",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "fs400_rukovodstvo_po_ekspluatacii.md#6",
        "plk200_reglament_obsluzhivaniya.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m06a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 34.16390769998543
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#2",
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#2",
        "kl12_konveyer_poisk_neispravnostey.md#2"
      ]
    },
    {
      "id": "m06b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 25.861325500067323
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "plk200_reglament_obsluzhivaniya.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#2",
        "plk200_reglament_obsluzhivaniya.md#1"
      ]
    },
    {
      "id": "m07a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 33.842725900001824
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#1",
        "plk200_reglament_obsluzhivaniya.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m07b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 34.3327575000003
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#1",
        "kl12_konveyer_poisk_neispravnostey.md#4"
      ]
    },
    {
      "id": "m08a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 0.5,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.5
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 25.026072600041516
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m08b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 34.571521000005305
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#4",
        "kl12_konveyer_poisk_neispravnostey.md#3",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#4"
      ]
    },
    {
      "id": "m09a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 33.59212180005852
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#2",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m09b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 33.80735799996182
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#4",
        "kl12_konveyer_poisk_neispravnostey.md#1"
      ]
    },
    {
      "id": "m10a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 23.834553999942727
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6"
      ]
    },
    {
      "id": "m10b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 24.297465899959207
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#7",
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#3",
        "kl12_konveyer_poisk_neispravnostey.md#6"
      ]
    },
    {
      "id": "m11a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 23.964422499993816
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#6",
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#0",
        "plk200_reglament_obsluzhivaniya.md#3"
      ]
    },
    {
      "id": "m11b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 21.717839800054207
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#6",
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#0",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "m12a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 24.164026399957947
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "plk200_reglament_obsluzhivaniya.md#0",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m12b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 32.25213290005922
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#4",
        "plk200_reglament_obsluzhivaniya.md#3",
        "plk200_reglament_obsluzhivaniya.md#1",
        "plk200_reglament_obsluzhivaniya.md#0",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "m13a",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 26.21574639994651
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "plk200_reglament_obsluzhivaniya.md#0"
      ]
    },
    {
      "id": "m13b",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 25.13222140003927
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#4",
        "fs400_rukovodstvo_po_ekspluatacii.md#7",
        "kl12_konveyer_poisk_neispravnostey.md#6",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "plk200_reglament_obsluzhivaniya.md#0"
      ]
    },
    {
      "id": "c01",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.5
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.5,
        "latency_s": 33.90492679993622
      },
      "top_chunks": [
        "fs400_rukovodstvo_po_ekspluatacii.md#6",
        "fs400_rukovodstvo_po_ekspluatacii.md#5",
        "kl12_konveyer_poisk_neispravnostey.md#1",
        "kl12_konveyer_poisk_neispravnostey.md#4",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "c02",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 24.626717500039376
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#5",
        "plk200_reglament_obsluzhivaniya.md#3",
        "plk200_reglament_obsluzhivaniya.md#0",
        "plk200_reglament_obsluzhivaniya.md#1",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    },
    {
      "id": "c03",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0,
        "latency_s": 23.73789210000541
      },
      "top_chunks": [
        "kl12_konveyer_poisk_neispravnostey.md#4",
        "plk200_reglament_obsluzhivaniya.md#3",
        "plk200_reglament_obsluzhivaniya.md#0",
        "kl12_konveyer_poisk_neispravnostey.md#0",
        "fs400_rukovodstvo_po_ekspluatacii.md#0"
      ]
    },
    {
      "id": "c04",
      "baseline": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 1.0,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 1.0
      },
      "reranked": {
        "recall": 1.0,
        "hit_rate": 1.0,
        "mrr": 0.5,
        "chunk_recall": 1.0,
        "chunk_hit_rate": 1.0,
        "chunk_mrr": 0.5,
        "latency_s": 34.183853000053205
      },
      "top_chunks": [
        "plk200_reglament_obsluzhivaniya.md#7",
        "fs400_rukovodstvo_po_ekspluatacii.md#6",
        "fs400_rukovodstvo_po_ekspluatacii.md#5",
        "plk200_reglament_obsluzhivaniya.md#0",
        "kl12_konveyer_poisk_neispravnostey.md#0"
      ]
    }
  ]
}
```
