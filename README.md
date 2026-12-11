# AI-Powered Data Cleaning, Standardization & UNSPSC Mapping


## Project Overview

An AI-powered data cleaning, standardization, and automated classification pipeline developed for a large-scale inventory and procurement dataset associated with the General Organization for Social Insurance (GOSI) in Saudi Arabia.

The project addresses the challenge of mapping inconsistent, unstructured, and multilingual item descriptions to the United Nations Standard Products and Services Code (UNSPSC), an internationally recognized classification system for products and services.

The solution combines Natural Language Processing (NLP), transformer-based semantic embeddings, fuzzy string matching, hierarchical classification context, and automated quality assurance to improve the efficiency and consistency of enterprise data classification.

## Project Scale

| Metric | Value |
|---|---|
| Inventory records | Approximately 91,400 |
| UNSPSC leaf categories | 13,294 |
| Supported languages | Arabic and English |
| Primary AI model | Multilingual E5-Large |
| Classification approach | Hybrid semantic and fuzzy matching |
| Quality assurance | Automated and human-assisted |
| Output format | Structured Excel datasets |

## Project Objectives

- Clean and standardize large-scale enterprise inventory data.
- Address inconsistent item descriptions and formatting.
- Automate item classification using artificial intelligence.
- Map inventory items to internationally recognized UNSPSC codes.
- Support multilingual Arabic and English data processing.
- Reduce manual classification workload.
- Identify potentially incorrect or ambiguous classifications.
- Improve data quality, governance, and consistency.
- Prepare standardized datasets for procurement analytics and business intelligence.

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation, cleaning and transformation |
| NumPy | Numerical and vector operations |
| PyTorch | Deep learning model inference |
| Sentence Transformers | Semantic embedding generation |
| Hugging Face Transformers | Pre-trained transformer models |
| Multilingual E5-Large | Multilingual semantic representation |
| RapidFuzz | Fuzzy string matching |
| OpenPyXL | Excel processing and reporting |
| Regular Expressions (Regex) | Text cleaning and normalization |
| Power BI | Data analysis and visualization layer |
| Microsoft Excel | Dataset inspection and quality assurance |

## AI Model

The primary semantic matching model used in this project is:

**intfloat/multilingual-e5-large**

The model generates numerical vector representations of text, allowing item descriptions and UNSPSC category descriptions to be compared based on semantic meaning rather than exact keyword similarity.

This approach is particularly useful for:

- Arabic and English descriptions.
- Cross-language semantic matching.
- Inconsistent product naming conventions.
- Synonyms and alternative terminology.
- Descriptions with different word orders.
- Items that share meaning but have limited lexical overlap.

An earlier implementation used the multilingual E5-Small model before progressing to E5-Large for stronger semantic representation.

## Key Features

### 1. Data Cleaning and Preprocessing

- Handling inconsistent Excel file structures.
- Automatic column and header identification.
- Missing value handling.
- Whitespace and special character normalization.
- Arabic text normalization.
- Standardization of English text.
- Combining relevant item attributes for richer classification context.
- Preparation of structured data for machine learning inference.

### 2. Semantic Similarity Matching

- Transformer-based text embedding generation.
- Multilingual semantic similarity calculations.
- Vector-based comparison between inventory items and UNSPSC categories.
- Batch processing of large datasets.
- Ranked retrieval of the most relevant category candidates.

### 3. Fuzzy String Matching

RapidFuzz is used to identify similarities between inventory descriptions and UNSPSC category titles, including descriptions containing:

- Spelling variations.
- Inconsistent terminology.
- Partial keyword matches.
- Different word arrangements.
- Minor formatting differences.

### 4. Hybrid Classification Approach

The pipeline combines semantic similarity and fuzzy string similarity to leverage both contextual understanding and textual overlap.

Semantic matching captures the underlying meaning of item descriptions, while fuzzy matching helps identify direct textual similarities.

This hybrid approach supports more informed classification decisions than relying exclusively on exact keyword matching.

### 5. Hierarchical UNSPSC Mapping

The UNSPSC classification hierarchy consists of four primary levels:

- Segment
- Family
- Class
- Commodity

The pipeline utilizes parent-key relationships to reconstruct category hierarchies and provide additional context during the classification process.

This helps distinguish between related categories and supports more meaningful item classification.

### 6. Alternative Category Recommendations

Instead of relying exclusively on a single predicted category, the pipeline retrieves multiple ranked UNSPSC candidates.

Each candidate can include:

- UNSPSC code.
- English category title.
- Arabic category title.
- Semantic similarity score.
- Alternative classification suggestions.

This enables human reviewers to evaluate competing classifications when the best match is uncertain.

### 7. Automated Quality Assurance

A dedicated quality assurance stage identifies potentially unreliable classifications using indicators such as:

- Low semantic similarity scores.
- Limited keyword overlap.
- Conflicting classification indicators.
- Ambiguous category candidates.
- Suspicious item-to-category relationships.

Potentially incorrect classifications are flagged and exported into a separate review dataset for manual validation.

### 8. Large-Scale Batch Processing

- Efficient processing of approximately 91,400 inventory records.
- Batch generation of text embeddings.
- Reusable UNSPSC category embeddings.
- Progress monitoring during model inference.
- Structured intermediate and final output files.

### 9. Data Export and Reporting

- Export of mapped inventory records into Excel.
- Dedicated datasets for suspicious classifications.
- Similarity and quality assurance scores.
- Alternative UNSPSC category recommendations.
- Structured outputs for Power BI analysis.
- Classification coverage and quality monitoring.

## System Architecture

```text
       GOSI Inventory Dataset
         (~91,400 Records)
                  |
                  v
       Data Cleaning & Validation
                  |
                  v
       Arabic / English Normalization
                  |
                  v
       Text Preparation & Enrichment
                  |
                  v
        +---------+---------+
        |                   |
        v                   v
 Semantic Matching     Fuzzy Matching
    E5-Large             RapidFuzz
        |                   |
        +---------+---------+
                  |
                  v
       Hybrid Candidate Ranking
                  |
                  v
       UNSPSC Hierarchy Mapping
                  |
                  v
       Automated Quality Assurance
                  |
          +-------+-------+
          |               |
          v               v
    Mapped Items     Flagged Items
          |               |
          |         Manual Review
          |               |
          +-------+-------+
                  |
                  v
       Standardized Dataset
                  |
                  v
       Excel / Power BI Analytics
```

## Dataset Structure

### Inventory Dataset

The source inventory dataset contains attributes such as:

| Field | Description |
|---|---|
| Item Number | Unique inventory item identifier |
| Item Description | Original product or item description |
| Item UOM | Unit of measurement |
| Category | Existing item classification |
| Costing | Costing-related attribute |
| Inventory Asset | Inventory asset indicator |
| Stock | Stock-related indicator |
| Purchasable | Purchasing availability indicator |

### UNSPSC Reference Dataset

| Field | Description |
|---|---|
| Key | Unique classification identifier |
| Parent Key | Parent classification identifier |
| Code | UNSPSC classification code |
| Title English | English category description |
| Title Arabic | Arabic category description |

### Classification Output

The resulting datasets contain information such as:

| Field | Description |
|---|---|
| Item Number | Original inventory identifier |
| Item Description | Original item description |
| UNSPSC Code | Predicted classification code |
| UNSPSC Title English | Matched English category |
| UNSPSC Title Arabic | Matched Arabic category |
| Semantic Score | Semantic similarity measurement |
| Alternative Matches | Additional category candidates |
| Suspicion Score | Classification quality indicator |
| Review Flag | Indicates whether manual review is recommended |

## Suggested Project Structure

```text
unspsc-data-mapping/
├── data/
│   └── sample_data/
├── scripts/
│   ├── data_cleaning.py
│   ├── text_normalization.py
│   ├── unspsc_hierarchy.py
│   ├── semantic_mapping.py
│   ├── hybrid_mapping.py
│   └── quality_assurance.py
├── notebooks/
├── outputs/
│   └── sample_results.xlsx
├── dashboards/
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 2. Install Dependencies

```bash
pip install pandas numpy torch sentence-transformers transformers rapidfuzz openpyxl
```

### 3. Load the Semantic Matching Model

```python
from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "intfloat/multilingual-e5-large"
)
```

### 4. Prepare the Input Data

Prepare an inventory dataset and a UNSPSC reference dataset containing the required classification fields.

### 5. Execute the Mapping Pipeline

Run the data cleaning, semantic matching, hybrid classification, and quality assurance stages in sequence using the corresponding project scripts.

### 6. Review the Results

Inspect the generated Excel datasets, validate flagged classifications, and use the standardized results for further analysis.

## Business Value

This solution demonstrates how artificial intelligence can support enterprise master data management and procurement classification.

Potential business benefits include:

- Reduced dependency on manual item classification.
- Improved inventory data consistency.
- Standardized procurement categories.
- More reliable procurement reporting.
- Improved data governance.
- Identification of potentially incorrect classifications.
- Better preparation of enterprise data for downstream analytics.
- Scalable processing of large multilingual datasets.

## Technical Skills Demonstrated

- Natural Language Processing (NLP)
- Artificial Intelligence
- Machine Learning Inference
- Transformer Models
- Semantic Search
- Vector Embeddings
- Fuzzy String Matching
- Hybrid Classification
- Multilingual Text Processing
- Data Engineering
- Data Cleaning and Standardization
- Feature Engineering
- Data Quality Assurance
- Hierarchical Data Processing
- Batch Processing
- Master Data Management
- Business Intelligence

## Challenges Addressed

- Large-scale dataset processing.
- Inconsistent Arabic and English descriptions.
- Missing or incomplete item information.
- Non-standard product naming conventions.
- Overlapping UNSPSC categories.
- Semantic ambiguity.
- Computational requirements of transformer-based inference.
- Identification of unreliable automated classifications.

## Limitations

- Semantic similarity does not guarantee correct classification.
- Generic or incomplete item descriptions may require manual validation.
- Closely related UNSPSC categories may produce similar scores.
- Model inference can be computationally expensive on CPU-based environments.
- Classification accuracy requires evaluation against a verified, human-labeled reference dataset.

## Future Improvements

- Fine-tuning transformer models on verified inventory classifications.
- Cross-encoder reranking for improved candidate selection.
- FAISS-based vector similarity search.
- Automated classification accuracy evaluation.
- Active learning using human-reviewed classifications.
- Integration with enterprise ERP and procurement systems.
- Deployment as a REST API.
- Interactive classification and review interface using Streamlit.
- Automated data quality monitoring.
- Cloud-based model inference and pipeline deployment.

## Data Privacy and Confidentiality

The original enterprise inventory dataset and sensitive organizational information are not included in this public repository.

Only authorized, anonymized, or synthetic sample data should be used to demonstrate the functionality of the pipeline.

This repository is intended to demonstrate technical implementation and does not represent an official GOSI or UNSPSC product.
