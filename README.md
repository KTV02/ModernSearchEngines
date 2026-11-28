# ModernSearchEngines
ModernSearchEngines contains the code to the final project to the course Modern Search Engines (INFO-4271) at the University of Tübingen. This project is a search engine that retrieves English related content about Tübingen.

## Setup

### Hardware Requirements
We use a query enhancement process to get better results for the user input. The model used for query enhancement is [Gemma2](https://huggingface.co/docs/transformers/main/en/model_doc/gemma2) (9B parameters). Ensure that you match the hardware requirements (RAM) for local usage, if you want to utilize the query preprocessing.

### Dependencies
The project is built using python for backend and NodeJS for frontend. The python dependencies are listed in `requirements.txt`.

### Installation
Run:
```
git clone https://github.com/KTV02/ModernSearchEngines.git
```

### Index database
During the course, the crawled index was stored on a database server that only the project team could reach over a private VPN. That server is not publicly accessible, so the hosted index cannot be queried from this repository.

## Usage
To run the web interface of the search engine on localhost proceed as follows:
1. Go inside ./NLP/ and run the UIInterface class. `cd ./NLP && python UIInterface.py`
2. Go inside ./UI/search_engine_ui `cd ./UI/search_engine_ui`. Do `npm install`. Then `npm run serve`
3. Enter search query (1) and hit "Search" (2)
![UI Tooltip](readme/readme5.png)

## Folder Structure

```markdown
ModernSearchEngines
├── GeoIRLK
│   └── distanceToTuebingenScorer.py
├── NLP
│   ├── KeywordFilter.py
│   ├── NLPOutput.txt
│   ├── NLPPipeline.py
│   ├── UIInterface.py
│   ├── final_results.csv
│   └── topicmodelingoutput.txt
├── README.md
├── UI
│   ├── READMEvue.txt
│   ├── package-lock.json
│   ├── search_engine_ui
│   │   ├── README.md
│   │   ├── babel.config.js
│   │   ├── jsconfig.json
│   │   ├── node_modules
│   │   ├── package-lock.json
│   │   ├── package.json
│   │   ├── public
│   │   │   ├── favicon.ico
│   │   │   └── index.html
│   │   ├── src
│   │   │   ├── App.vue
│   │   │   ├── assets
│   │   │   │   ├── background.webp
│   │   │   │   ├── logo.png
│   │   │   │   └── logoUni.png
│   │   │   ├── components
│   │   │   │   ├── HomePage.vue
│   │   │   │   ├── ImportPage.vue
│   │   │   │   ├── LinkedBoxes.vue
│   │   │   │   ├── Modal_component.vue
│   │   │   │   ├── SearchComponent.vue
│   │   │   │   ├── TreeComponent.vue
│   │   │   │   └── TreeNodeComponent.vue
│   │   │   ├── main.js
│   │   │   └── router
│   │   │       └── index.js
│   │   └── vue.config.js
│   └── topicTree.py
├── pipeline.drawio
├── readme
│   ├── file_structure.md
│   └── readme5.png
├── retriever
│   ├── bm25.py
│   ├── bm25_cache.pkl
│   ├── compute_features.py
│   ├── data
│   │   ├── X.csv
│   │   ├── groups.csv
│   │   └── y.csv
│   ├── final_results.csv
│   ├── lgb_ranker_model1.txt
│   ├── output.txt
│   ├── query_preprocessor.py
│   ├── results
│   ├── topicmodelling.py
│   ├── vectorspace.py
│   ├── vectorspaceintersection.py
│   ├── xgb_ranker_model.json
└── webcrawler
    ├── NLPforKeywords_RAKE_NER.py
    ├── NLPforKeywords_TOPIC_MODELLING.py
    ├── crawler.py
    ├── createDatabaseOverview.py
    ├── localCrawler.py
    ├── pagerank.py
    ├── recheckKeyword.py
    ├── sync_database.py

```

## License
[MIT](https://choosealicense.com/licenses/mit/)